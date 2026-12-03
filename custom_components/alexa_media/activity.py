"""Acquire account activity from Alexa's recent voice history."""

import asyncio
from asyncio import timeout
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import blake2s
import logging
import random
from secrets import token_bytes
import time

from alexapy import AlexaAPI, AlexapyConnectionError, AlexapyLoginError, hide_email
from alexapy.errors import AlexapyTooManyRequestsError

from .const import (
    LAST_CALLED_429_BACKOFF_INITIAL_S,
    LAST_CALLED_429_BACKOFF_MAX_S,
    LAST_CALLED_COALESCE_WINDOW_MS,
    LAST_CALLED_CONN_BACKOFF_S,
    LAST_CALLED_DEBOUNCE_S,
    LAST_CALLED_ITEMS,
    LAST_CALLED_LOGIN_BACKOFF_S,
    LAST_CALLED_LOOKBACK_MS,
    LAST_CALLED_RETRY_DELAY_S,
    LAST_CALLED_RETRY_LIMIT,
    LAST_CALLED_SUCCESS_PACE_S,
)
from .helpers import report_relogin_required

_LOGGER = logging.getLogger(__name__)
_VALIDATION = logging.getLogger(f"{__name__}.validation")
_HISTORY_REQUEST_TIMEOUT = 10.0
_MISSING = object()
# Timestamp bounds used by alexa-remote2 8.1.1.
_HINT_TOLERANCE_MS = 10_000
_INITIAL_WATERMARK_MS = 30_000


def valid_summary(summary: object) -> bool:
    """Return True if summary looks like a real spoken utterance."""
    if not isinstance(summary, str):
        return False
    summary = summary.strip()
    return bool(summary) and any(ch.isalnum() for ch in summary)


def timestamp_ms(value):
    """Normalize Alexa timestamps for comparison and publication."""
    try:
        ts = int(value or 0)
    except (ValueError, TypeError, OverflowError):
        return 0
    return ts * 1000 if 0 < ts < 10_000_000_000 else ts


def _same_push_settings(previous: tuple, current: tuple) -> bool:
    """Compare JSON settings with JavaScript strict equality."""
    for before, after in zip(previous, current, strict=True):
        if type(before) in (int, float) and type(after) in (int, float):
            if before != after:
                return False
        elif isinstance(before, (bool, str)) and type(before) is type(after):
            if before != after:
                return False
        elif before is not after:
            return False
    return True


def network_allowed(login) -> bool:
    """Check that the Alexa session can still make requests."""
    return (
        not login.close_requested
        and not login.session.closed
        and login.status.get("login_successful", False)
    )


@asynccontextmanager
async def history_request(hass, account, login) -> AsyncIterator[bool]:
    """Serialize history reads and set the cooldown before releasing the lock."""
    lock = account.setdefault("last_called_api_lock", asyncio.Lock())
    if lock.locked():
        _LOGGER.debug(
            "%s: Waiting for Alexa history request lock", hide_email(login.email)
        )
    async with lock:
        allowed = (
            not account.get("last_called_unloading")
            and account.get("login_obj", login) is login
            and network_allowed(login)
            and time.monotonic() >= account.get("activity_backoff_until", 0)
        )
        try:
            if allowed:
                async with timeout(_HISTORY_REQUEST_TIMEOUT):
                    yield True
            else:
                yield False
        except AlexapyTooManyRequestsError:
            previous = account.get("activity_429_backoff", 0)
            backoff = min(
                max(
                    previous * 2,
                    LAST_CALLED_429_BACKOFF_INITIAL_S,
                    random.uniform(30, 63),  # nosec B311
                ),
                LAST_CALLED_429_BACKOFF_MAX_S,
            )
            account["activity_429_backoff"] = backoff
            account["activity_backoff_until"] = (
                time.monotonic()
                + backoff
                + random.uniform(0, min(5, backoff * 0.1))  # nosec B311
            )
            raise
        except AlexapyLoginError:
            account["activity_backoff_until"] = (
                time.monotonic() + LAST_CALLED_LOGIN_BACKOFF_S
            )
            report_relogin_required(hass, login, login.email)
            raise
        except (AlexapyConnectionError, TimeoutError) as error:
            account["activity_backoff_until"] = (
                time.monotonic() + LAST_CALLED_CONN_BACKOFF_S
            )
            if isinstance(error, TimeoutError):
                _LOGGER.debug(
                    "%s: Alexa history request timed out", hide_email(login.email)
                )
                raise AlexapyConnectionError(
                    "Alexa history request timed out"
                ) from error
            raise
        else:
            if allowed:
                account.pop("activity_429_backoff", None)


class ActivityWorker:
    """Coalesce account hints and probe one RVH page per attempt."""

    def __init__(self, hass, account, login, publish):
        self.hass = hass
        self.account = account
        self.login = login
        self.publish = publish
        self.pending: dict[tuple[str, str], int] = {}
        self.watermarks: dict[str, int] = account.setdefault("activity_watermarks", {})
        self.email = hide_email(login.email)
        self._validation_key = token_bytes(32)
        self.stopped = False
        self.task: asyncio.Task | None = None
        self.next_probe = 0.0
        self.volumes: dict[str, tuple[tuple, int]] = {}
        self.equalizers: dict[str, tuple[tuple, int]] = {}
        _LOGGER.debug("%s: Created account activity worker", self.email)

    def stop(self) -> None:
        """Retire a replaced worker and cancel its outstanding request."""
        self.stopped = True
        if self.task is not None:
            self.task.cancel()

    def observe_volume(self, serial: str, payload: dict) -> None:
        """Recognize first or unchanged volume state, or a nearby equalizer push."""
        now = int(time.monotonic() * 1000)
        settings = (
            payload.get("volumeSetting", _MISSING),
            payload.get("isMuted", _MISSING),
        )
        previous = self.volumes.get(serial)
        equalizer = self.equalizers.get(serial)
        if previous is None:
            self.hint(serial, payload.get("destinationUserId"), "first volume")
        elif _same_push_settings(previous[0], settings):
            self.hint(serial, payload.get("destinationUserId"), "repeated volume")
        elif equalizer and now - equalizer[1] < LAST_CALLED_COALESCE_WINDOW_MS:
            self.hint(
                serial, payload.get("destinationUserId"), "volume after equalizer"
            )
        else:
            _LOGGER.debug("%s: Activity hint rejected: isolated volume", self.email)
        self.volumes[serial] = (settings, now)

    def observe_equalizer(self, serial: str, payload: dict) -> None:
        """Recognize first or unchanged equalizer state, or a nearby volume push."""
        now = int(time.monotonic() * 1000)
        settings = tuple(
            payload.get(key, _MISSING) for key in ("bass", "treble", "midrange")
        )
        previous = self.equalizers.get(serial)
        volume = self.volumes.get(serial)
        if previous is None:
            self.hint(serial, payload.get("destinationUserId"), "first equalizer")
        elif _same_push_settings(previous[0], settings):
            self.hint(serial, payload.get("destinationUserId"), "repeated equalizer")
        elif volume and now - volume[1] < LAST_CALLED_COALESCE_WINDOW_MS:
            self.hint(
                serial, payload.get("destinationUserId"), "equalizer after volume"
            )
        else:
            _LOGGER.debug("%s: Activity hint rejected: isolated equalizer", self.email)
        self.equalizers[serial] = (settings, now)

    def _validation_labels(self, keys):
        """Return unlinkable labels scoped to this worker, without logging IDs."""
        return sorted(
            blake2s(
                repr(key).encode(), key=self._validation_key, digest_size=8
            ).hexdigest()
            for key in keys
        )

    def _validation_account_relation(self, customer):
        account_id = getattr(self.login, "customer_id", None)
        if not isinstance(customer, str) or not customer:
            return "field-missing"
        if not isinstance(account_id, str) or not account_id:
            return "account-unknown"
        return "equal" if customer == account_id else "different"

    def _validation_page(self, records, unresolved):
        for record in records:
            if not isinstance(record, dict):
                continue
            description = record.get("description")
            summary = (
                description.get("summary") if isinstance(description, dict) else None
            )
            if (
                not valid_summary(summary)
                or not AlexaAPI._is_usable_history_activity(record)
                or record.get("utteranceType") in ("ASR_TIMEOUT", "WAKE_WORD_ONLY")
            ):
                continue
            serial = record.get("deviceSerialNumber")
            customer = record.get("customerId")
            present = isinstance(customer, str) and bool(customer)
            same_device = [key for key in unresolved if key[0] == serial]
            equal = [key for key in same_device if present and key[1] == customer]
            different = [key for key in same_device if present and key[1] != customer]
            other_equal = [
                key
                for key in unresolved
                if present and key[0] != serial and key[1] == customer
            ]
            _VALIDATION.debug(
                "RVH_PROFILE record customerId_present=%s vs_account=%s "
                "same_device_equal=%s same_device_different=%s "
                "same_device_candidates=%s other_device_equal=%s",
                present,
                self._validation_account_relation(customer),
                self._validation_labels(equal),
                self._validation_labels(different),
                self._validation_labels(same_device),
                self._validation_labels(other_equal),
            )

    def hint(self, serial: str, customer: str | None, reason: str) -> None:
        """Queue a device/profile entry using local push receipt time."""
        if self.stopped or self.account.get("last_called_unloading"):
            _LOGGER.debug("%s: Activity hint rejected: worker stopping", self.email)
            return
        if _VALIDATION.isEnabledFor(logging.DEBUG):
            present = isinstance(customer, str) and bool(customer)
            _VALIDATION.debug(
                "RVH_PROFILE qualifying push reason=%s destinationUserId_present=%s "
                "vs_account=%s keys=%s",
                reason,
                present,
                self._validation_account_relation(customer),
                self._validation_labels([(serial, customer)]) if present else [],
            )
        if not isinstance(customer, str) or not customer:
            _LOGGER.debug("%s: Activity hint rejected: missing profile", self.email)
            return
        self.pending.setdefault((serial, customer), int(time.time() * 1000))
        _LOGGER.debug(
            "%s: Activity hint accepted (%s): pending=%d oldest_ms=%d newest_ms=%d",
            self.email,
            reason,
            len(self.pending),
            min(self.pending.values()),
            max(self.pending.values()),
        )
        if self.task is None or self.task.done():
            self.task = self.hass.async_create_background_task(
                self.run(), f"alexa_media.activity.{self.email}"
            )

    def match(self, records, unresolved):
        """Select eligible records and retire only the entries they match."""
        if _VALIDATION.isEnabledFor(logging.DEBUG):
            self._validation_page(records, unresolved)
        matched = []
        keys = set()
        cold_floor = int(time.time() * 1000) - _INITIAL_WATERMARK_MS
        for record in sorted(
            (item for item in records if isinstance(item, dict)),
            key=lambda item: timestamp_ms(item.get("creationTimestamp")),
        ):
            serial = record.get("deviceSerialNumber")
            customer = record.get("customerId")
            if not isinstance(serial, str) or not isinstance(customer, str):
                continue
            hint_at = unresolved.get((serial, customer))
            if hint_at is None:
                continue
            ts = timestamp_ms(record.get("creationTimestamp"))
            if ts < hint_at - _HINT_TOLERANCE_MS or ts <= self.watermarks.get(
                serial, cold_floor
            ):
                continue
            description = record.get("description")
            summary = (
                description.get("summary") if isinstance(description, dict) else None
            )
            if (
                not valid_summary(summary)
                or not AlexaAPI._is_usable_history_activity(record)
                or record.get("utteranceType") in ("ASR_TIMEOUT", "WAKE_WORD_ONLY")
            ):
                continue
            self.watermarks[serial] = ts
            keys.add((serial, customer))
            matched.append(
                {
                    "serial": serial,
                    "timestamp": ts,
                    "summary": summary.strip(),
                    "response": str(record.get("alexaResponse") or "").strip() or None,
                }
            )
        for key in keys:
            del unresolved[key]
        if _VALIDATION.isEnabledFor(logging.DEBUG):
            _VALIDATION.debug(
                "RVH_PROFILE matched_and_retired=%s retained=%s",
                self._validation_labels(keys),
                self._validation_labels(unresolved),
            )
        _LOGGER.debug(
            "%s: Activity match: records=%d eligible=%d retired=%d unresolved=%d",
            self.email,
            len(records),
            len(matched),
            len(keys),
            len(unresolved),
        )
        return matched

    async def run(self) -> None:
        """Drain snapshots without consuming hints received during an attempt."""
        _LOGGER.debug("%s: Activity worker started", self.email)
        try:
            while self.pending:
                await asyncio.sleep(LAST_CALLED_DEBOUNCE_S)
                await asyncio.sleep(max(0, self.next_probe - time.monotonic()))
                unresolved, self.pending = self.pending, {}
                try:
                    outcome = await self.probe(unresolved)
                except Exception as error:
                    _LOGGER.debug(
                        "%s: Unexpected activity probe error (%s)",
                        self.email,
                        type(error).__name__,
                    )
                    outcome = "exception"
                if _VALIDATION.isEnabledFor(logging.DEBUG):
                    _VALIDATION.debug(
                        "RVH_PROFILE burst outcome=%s retired_unresolved=%s pending=%s",
                        outcome,
                        self._validation_labels(unresolved),
                        self._validation_labels(self.pending),
                    )
                _LOGGER.debug(
                    "%s: Activity burst finished (%s): retired %d unresolved, "
                    "preserved %d pending",
                    self.email,
                    outcome,
                    len(unresolved),
                    len(self.pending),
                )
            _LOGGER.debug("%s: Activity worker idle", self.email)
        except asyncio.CancelledError:
            _LOGGER.debug("%s: Activity worker cancelled", self.email)
            raise
        finally:
            _LOGGER.debug("%s: Activity worker stopped", self.email)

    async def probe(self, unresolved: dict[tuple[str, str], int]) -> str:
        """Retry a burst within a fixed budget, including throttled attempts."""
        for attempt in range(LAST_CALLED_RETRY_LIMIT + 1):
            start = max(0, min(unresolved.values()) - LAST_CALLED_LOOKBACK_MS)
            if attempt:
                await asyncio.sleep(LAST_CALLED_RETRY_DELAY_S)
            while True:
                delay = self.account.get("activity_backoff_until", 0) - time.monotonic()
                if delay > 0:
                    _LOGGER.debug("%s: Activity cooldown %.1fs", self.email, delay)
                    await asyncio.sleep(delay)
                try:
                    async with history_request(
                        self.hass, self.account, self.login
                    ) as allowed:
                        if allowed:
                            _LOGGER.debug(
                                "%s: Activity probe %d/%d: start_ms=%d "
                                "end=AlexaPy default (now + 24h) max_records=%d",
                                self.email,
                                attempt + 1,
                                LAST_CALLED_RETRY_LIMIT + 1,
                                start,
                                LAST_CALLED_ITEMS,
                            )
                            records = await AlexaAPI.get_customer_history_records(
                                self.login,
                                start_time=start,
                                max_record_size=LAST_CALLED_ITEMS,
                            )
                            break
                        if (
                            self.account.get("activity_backoff_until", 0)
                            <= time.monotonic()
                        ):
                            return "session unavailable"
                except (AlexapyTooManyRequestsError, AlexapyConnectionError) as error:
                    _LOGGER.debug(
                        "%s: Activity history read failed (%s)",
                        self.email,
                        type(error).__name__,
                    )
                    records = None
                    break
                except AlexapyLoginError:
                    return "authentication required"

            _LOGGER.debug(
                "%s: Activity probe returned %s normalized records",
                self.email,
                len(records) if isinstance(records, list) else "unavailable",
            )
            if isinstance(records, list) and (
                matched := self.match(records, unresolved)
            ):
                await self.publish(matched)
                self.next_probe = time.monotonic() + LAST_CALLED_SUCCESS_PACE_S
                if not unresolved:
                    return "published"
        return "retry budget exhausted"
