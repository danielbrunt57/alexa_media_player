"""Select Last Called and publish consistent account transitions."""

import asyncio
import logging

from alexapy import AlexaAPI, AlexapyConnectionError, AlexapyLoginError, hide_email
from alexapy.errors import AlexapyTooManyRequestsError
from homeassistant.core import HomeAssistant
from homeassistant.helpers.dispatcher import async_dispatcher_send

from .activity import history_request, parent_timestamp, timestamp_ms
from .const import DOMAIN, LAST_CALLED_ITEMS
from .helpers import get_account_or_none, is_http2_enabled, last_called_player
from .notify import async_refresh_notify_targets

_LOGGER = logging.getLogger(__name__)


def valid_summary(summary: object) -> bool:
    """Return true for a normalized transcript containing command text."""
    return isinstance(summary, str) and any(ch.isalnum() for ch in summary)


def eligible_activity(record):
    """Build a public payload using the parent interaction timestamp."""
    if not isinstance(record, dict):
        return None
    serial = record.get("deviceSerialNumber")
    description = record.get("description")
    summary = description.get("summary") if isinstance(description, dict) else None
    if (
        not isinstance(serial, str)
        or not serial
        or not valid_summary(summary)
        or record.get("utteranceType")
        in ("DEVICE_ARBITRATION", "ASR_TIMEOUT", "WAKE_WORD_ONLY")
    ):
        return None

    timestamp = parent_timestamp(record)
    if timestamp <= 0:
        return None
    return {
        "serialNumber": serial,
        "timestamp": timestamp,
        "summary": summary.strip(),
        "response": str(record.get("alexaResponse") or "").strip() or None,
    }


def is_dnd_voice_toggle(last_called: dict) -> bool:
    summary = " ".join(((last_called.get("summary") or "").strip().lower()).split())
    response = " ".join(((last_called.get("response") or "").strip().lower()).split())

    # Normalize apostrophes (replace smart quotes with ASCII)
    summary = summary.replace("\u2019", "'").replace("\u2018", "'")
    response = response.replace("\u2019", "'").replace("\u2018", "'")

    return (
        "do not disturb" in summary
        or "won't disturb you" in response
        or "do not disturb is now off" in response
    )


async def publish_last_called(
    hass: HomeAssistant,
    email: str,
    last_called: dict,
    *,
    account: dict,
    login_obj,
) -> None:
    """Publish one account transition after writing its media-player states."""

    def account_is_live():
        return (
            get_account_or_none(hass, email, getattr(login_obj, "url", None)) is account
            and account.get("login_obj", login_obj) is login_obj
            and not account.get("last_called_unloading")
        )

    serial = last_called.get("serialNumber")
    ts = timestamp_ms(last_called.get("timestamp"))
    if not isinstance(serial, str) or not serial or ts <= 0:
        return
    payload = {**last_called, "timestamp": ts}

    if not account_is_live():
        return
    async with account.setdefault("last_called_transition_lock", asyncio.Lock()):
        if not account_is_live():
            return

        previous = account.get("last_called") or {}
        if ts <= timestamp_ms(previous.get("timestamp")):
            return

        players = tuple(
            player
            for player in account.get("entities", {}).get("media_player", {}).values()
            if player is not None and player.last_called_ready
        )
        winner = last_called_player(players, serial)
        account["last_called"] = payload
        changed = [
            player
            for player in players
            if player.apply_last_called(payload, player is winner)
        ]
        for player in changed:
            player.async_write_ha_state()

        if changed:
            await async_refresh_notify_targets(hass)

        if not account_is_live():
            return
        if changed and winner is not None and winner.last_called_ready:
            hass.bus.async_fire(
                "alexa_media_last_called_event",
                {
                    "last_called": winner.device_serial_number,
                    "name": winner.device_name,
                    "timestamp": ts,
                    "summary": payload.get("summary"),
                    "response": payload.get("response"),
                    "entity_id": winner.entity_id,
                },
            )
        async_dispatcher_send(
            hass,
            f"{DOMAIN}_{hide_email(email)}"[:32],
            {"last_called_change": dict(payload)},
        )

        # The polling fallback still refreshes playback on every ready player.
        if changed and not is_http2_enabled(
            hass, email, getattr(login_obj, "url", None)
        ):
            for player in players:
                if player.last_called_ready:
                    player.async_schedule_update_ha_state(force_refresh=True)


async def refresh_last_called(hass, login_obj, email, last_called=None):
    """Read historical Last Called directly, without consuming activity hints."""
    account = get_account_or_none(hass, email, getattr(login_obj, "url", None))
    if account is None or account.get("last_called_unloading"):
        return
    if last_called is None:
        try:
            async with history_request(hass, account, login_obj) as allowed:
                if not allowed:
                    return
                records = await AlexaAPI.get_customer_history_records(
                    login_obj, max_record_size=LAST_CALLED_ITEMS
                )
        except (AlexapyTooManyRequestsError, AlexapyConnectionError, AlexapyLoginError):
            _LOGGER.debug(
                "%s: Historical Last Called refresh failed", hide_email(email)
            )
            return

        last_called = max(
            (
                activity
                for record in records or ()
                if (activity := eligible_activity(record)) is not None
            ),
            key=lambda activity: activity["timestamp"],
            default=None,
        )

    if not isinstance(last_called, dict) or not valid_summary(
        last_called.get("summary")
    ):
        return
    await publish_last_called(
        hass, email, last_called, account=account, login_obj=login_obj
    )


async def publish_activity(hass, account, login, records, update_dnd_state):
    """Filter acquired records and publish only eligible HA voice commands."""
    if account.get("last_called_unloading") or account.get("login_obj") is not login:
        return None
    found = []
    seen = set()
    for record in records:
        if (activity := eligible_activity(record)) is None:
            continue
        key = (activity["serialNumber"], activity["timestamp"])
        if key not in seen:
            seen.add(key)
            found.append(activity)
    if not found:
        return None
    found.sort(key=lambda voice: voice["timestamp"])
    players = tuple(
        player
        for player in account.get("entities", {}).get("media_player", {}).values()
        if player is not None
    )
    for activity in found:
        voice = activity.copy()
        voice["serial"] = voice.pop("serialNumber")
        player = last_called_player(players, voice["serial"])
        hass.bus.async_fire(
            "alexa_media_voice_command",
            {**voice, "entity_id": getattr(player, "entity_id", None)},
        )
    await publish_last_called(
        hass, login.email, found[-1], account=account, login_obj=login
    )
    if any(is_dnd_voice_toggle(voice) for voice in found):
        await update_dnd_state(login)
