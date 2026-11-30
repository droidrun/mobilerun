"""Capture three recent ATC events on a cloud iPhone."""

import argparse
from datetime import datetime
from pathlib import Path

from mobilerun_functions import Context
from pydantic import BaseModel, Field

from mobilerun.sandbox import cloud
from mobilerun.sandbox.app import deploy
from mobilerun.sandbox.packaging import package


class Input(BaseModel):
    map_wait_s: float = 9.0


class Event(BaseModel):
    airport_code: str | None = None
    relative_time: str | None = None
    event_title: str | None = None
    flight_call_sign: str | None = None
    event_link: str | None = None
    transcript_text: str | None = None
    map_screenshot: str
    transcript_screenshot: str


class Output(BaseModel):
    captured_at: datetime
    events: list[Event] = Field(min_length=3, max_length=3)


# Add a schedule and a webhook endpoint ID only after a successful live run.
@cloud(
    "atc-new-routine-v2",
    files_folder="atc",
    files={
        "event_1_map.jpg": "events.0.map_screenshot",
        "event_1_transcript.jpg": "events.0.transcript_screenshot",
        "event_2_map.jpg": "events.1.map_screenshot",
        "event_2_transcript.jpg": "events.1.transcript_screenshot",
        "event_3_map.jpg": "events.2.map_screenshot",
        "event_3_transcript.jpg": "events.2.transcript_screenshot",
    },
)
def main(input: Input, ctx: Context) -> Output:
    # Labels and roles observed on the iPhone.
    LABELS = {
        "new": "New",
        "latest": "Latest Events",
        "more": "More options",
        "copy": "Copy Link",
        "transcripts": "View Transcripts",
        "close": "Close",
        "close_search": "Close search",
        "search": "Search",
        "paste": "Paste",
        "grabber": "Sheet Grabber",
        "button": "Button",
        "text": "StaticText",
        "textfield": "TextField",
    }
    import base64
    import io
    import json
    import re
    import time
    from datetime import datetime, timezone

    from mobilerun_functions import NotAvailableError, ScriptError
    from PIL import Image, ImageDraw, ImageFont

    def placeholder_jpeg():
        image = Image.new("L", (320, 80), 100)
        ImageDraw.Draw(image).text(
            (160, 40),
            "no screenshot",
            anchor="mm",
            fill=240,
            font=ImageFont.load_default(size=18),
        )
        with io.BytesIO() as data:
            image.save(data, format="JPEG", quality=65, optimize=True)
            return base64.b64encode(data.getvalue()).decode("ascii")

    def build_output(events, captured_at):
        text_fields = (
            "airport_code",
            "relative_time",
            "event_title",
            "flight_call_sign",
            "event_link",
            "transcript_text",
        )
        screenshot_fields = ("map_screenshot", "transcript_screenshot")
        placeholder = placeholder_jpeg()
        count = 0
        values = []
        replaceable = []
        for i in range(1, 4):
            event = events[i - 1] if i <= len(events) else {}
            item = {field: event.get(field) for field in text_fields}
            for field in screenshot_fields:
                value = event.get(field)
                if not value:
                    value = placeholder
                    count += 1
                elif len(value) > len(placeholder):
                    replaceable.append((len(value), i - 1, field))
                item[field] = value
            values.append(item)
        output = Output(captured_at=captured_at, events=values)
        for _, index, field in sorted(replaceable, reverse=True):
            if len(output.model_dump_json(by_alias=True).encode("utf-8")) <= 512 * 1024:
                break
            setattr(output.events[index], field, placeholder)
            count += 1
        if len(output.model_dump_json(by_alias=True).encode("utf-8")) > 512 * 1024:
            raise ScriptError(
                "atc_result_too_large",
                "Result exceeds 512 KiB even after screenshot substitutions",
            )
        return output, count

    started = time.monotonic()
    deadline = started + 540
    run_deadline = getattr(ctx.run, "deadline", None)
    if isinstance(run_deadline, datetime):
        if run_deadline.tzinfo is None:
            run_deadline = run_deadline.replace(tzinfo=timezone.utc)
        deadline = min(
            deadline,
            started + (run_deadline - datetime.now(timezone.utc)).total_seconds(),
        )

    def require_budget():
        if deadline - time.monotonic() < 45:
            raise ScriptError(
                "atc_deadline", "Insufficient time remaining to safely continue"
            )

    transient_retries = 0

    def transient(exc):
        return (
            getattr(exc, "status_code", None) in (502, 503, 504)
            or isinstance(exc, (ConnectionError, TimeoutError))
            or any(
                cls.__name__ in ("APIConnectionError", "APITimeoutError")
                and cls.__module__.startswith("mobilerun_sdk")
                for cls in type(exc).__mro__
            )
        )

    def call(fn, *args, **kw):
        nonlocal transient_retries
        for attempt in range(3):
            require_budget()
            try:
                return fn(*args, **kw)
            except Exception as exc:
                if not transient(exc) or attempt == 2:
                    raise
                delay = (2, 5)[attempt]
                if deadline - time.monotonic() - 45 <= delay:
                    raise ScriptError(
                        "atc_deadline",
                        f"No budget left to retry transient error: {exc}",
                    ) from exc
                transient_retries += 1
                status = getattr(exc, "status_code", None) or type(exc).__name__
                name = getattr(fn, "__name__", type(fn).__name__)
                ctx.log.info(
                    f"transient {status} on {name}(); retry {attempt + 1}/2 in {delay}s"
                )
                time.sleep(delay)

    def ui():
        require_budget()
        state = call(device.ui)
        require_budget()
        return state

    app = "com.enhancedradar.atc"
    device = ctx.device()

    def start_atc():
        require_budget()
        try:
            device.start_app(app)
        except Exception as exc:
            if not transient(exc):
                raise
            state = ui()
            if foreground(state) != app:
                raise
            ctx.log.info(
                "transient start_app; ATC foreground confirmed without repeating action"
            )

    def fatal_device_error(exc):
        return isinstance(exc, NotAvailableError) or getattr(
            exc, "status_code", None
        ) in (401, 403)

    foreground_calls = 0

    def foreground(state):
        return state.focused_app or (
            state.phone_state.package_name if state.phone_state else None
        )

    def guard(state):
        nonlocal foreground_calls
        package = foreground(state)
        if package == app:
            return
        foreground_calls += 1
        current = call(device.current_app_id)
        if current != app or (package and package != app):
            start_atc()
            raise ScriptError(
                "atc_foreground_changed",
                "Foreground app changed; reopened ATC without tapping the other app",
            )

    def normalized(value):
        return " ".join(value.split()).casefold()

    def label(node):
        return (
            node.text
            or node.label
            or node.value
            or node.content_description
            or node.resource_id
            or ""
        )

    def role(node):
        return node.class_name or ""

    def texts(state):
        return [
            label(n)
            for n in state.elements or ()
            if label(n) and not n.hidden and not n.offscreen
        ]

    def find(state, wanted, expected_role=None):
        options = (wanted,) if isinstance(wanted, str) else wanted
        for node in state.elements or ():
            value = label(node).casefold()
            if (
                not node.hidden
                and not node.offscreen
                and any(x.casefold() in value for x in options)
                and (
                    not expected_role
                    or expected_role.casefold() in role(node).casefold()
                )
            ):
                return node
        return None

    def required(state, wanted, expected_role=None, exact=False):
        for attempt in range(12):
            node = (
                next(
                    (
                        n
                        for n in state.elements or ()
                        if not n.hidden
                        and not n.offscreen
                        and normalized(label(n)) == normalized(wanted)
                        and (
                            not expected_role
                            or expected_role.casefold() in role(n).casefold()
                        )
                    ),
                    None,
                )
                if exact
                else find(state, wanted, expected_role)
            )
            if node is not None:
                return node
            if attempt < 11:
                time.sleep(0.5)
                state = ui()
        raise ScriptError(
            "atc_element_missing",
            f"Missing {wanted!r}; visible texts: {texts(state)!r}",
        )

    def transition(target, expected_name, expect, source, select, action="tap"):
        state = ui()
        for attempt in range(3):
            require_budget()
            if attempt:
                state = ui()
            guard(state)
            if expect(state):
                return state
            node = select(state) if source(state) else None
            if not node:
                time.sleep(0.5)
                state = ui()
                guard(state)
                if expect(state):
                    return state
                node = select(state) if source(state) else None
                if not node:
                    raise ScriptError(
                        "atc_navigation_failed",
                        f"{action} {target!r}: expected {expected_name}; source screen lost; visible texts: {texts(state)!r}",
                    )
            if node:
                if isinstance(node, tuple):
                    node, state = node
                if attempt:
                    ctx.log.info(f"retry {action} {target!r} ({attempt + 1}/3)")
                guard(state)
                try:
                    if action == "tap":
                        device.tap_node(node)
                    elif action == "long_press":
                        device.long_press(*node.center)
                    else:
                        x, y = node.center
                        device.swipe(x, y, x, 700, ms=400)
                except Exception as exc:
                    if not transient(exc):
                        raise
                    ctx.log.info(
                        f'transient {getattr(exc, "status_code", None) or type(exc).__name__} on {action} {target!r}; checking screen'
                    )
            for _ in range(4):
                time.sleep(0.5)
                state = ui()
                guard(state)
                if expect(state):
                    return state
        raise ScriptError(
            "atc_navigation_failed",
            f"{action} {target!r}: expected {expected_name}; visible texts: {texts(state)!r}",
        )

    def tap_until(target, expected_name, expect, source, role_name=None, selector=None):
        return transition(
            target,
            expected_name,
            expect,
            source,
            selector or (lambda s: find(s, target, role_name)),
        )

    def is_home(state):
        return not any(
            find(state, value)
            for value in (
                LABELS["latest"],
                LABELS["grabber"],
                LABELS["close_search"],
                LABELS["more"],
                LABELS["copy"],
                LABELS["transcripts"],
            )
        ) and any(
            normalized(label(n)) == normalized(LABELS["search"])
            and LABELS["button"].casefold() in role(n).casefold()
            and not n.hidden
            and not n.offscreen
            for n in state.elements or ()
        )

    def is_latest(state):
        return bool(
            find(state, LABELS["latest"])
            and not find(state, "•", LABELS["text"])
            and any(
                "button" in role(n).casefold()
                and not n.hidden
                and not n.offscreen
                and re.match(r"^[A-Z]{3},\s*.+? ago,", label(n), re.I)
                for n in state.elements or ()
            )
        )

    def is_menu(state):
        return bool(find(state, LABELS["copy"]) and find(state, LABELS["transcripts"]))

    def is_search(state):
        return bool(
            find(state, LABELS["close_search"], LABELS["button"])
            and any(
                "textfield" in role(n).casefold() and not n.hidden and not n.offscreen
                for n in state.elements or ()
            )
        )

    def is_transcript(state):
        return bool(
            find(state, "•", LABELS["text"])
            and find(state, LABELS["grabber"], LABELS["button"])
            and not find(state, LABELS["latest"])
        )

    def is_detail_controls(state):
        return bool(
            find(state, LABELS["close"], LABELS["button"])
            and find(state, LABELS["more"], LABELS["button"])
            and any(
                find(state, value)
                for value in ("Replay timeline", "Pause replay", "Play replay")
            )
            and not any(
                find(state, value)
                for value in (
                    LABELS["latest"],
                    LABELS["copy"],
                    LABELS["transcripts"],
                    "Dismiss context menu",
                    LABELS["grabber"],
                )
            )
        )

    def overlap(a, b):
        left = set(re.findall(r"\w+", normalized(a)))
        right = set(re.findall(r"\w+", normalized(b)))
        left_ids = {token for token in left if any(c.isdigit() for c in token)}
        right_ids = {token for token in right if any(c.isdigit() for c in token)}
        if left_ids != right_ids:
            return 0.0
        return len(left & right) / max(len(left), len(right), 1)

    def header_texts(state):
        more = find(state, LABELS["more"], LABELS["button"])
        if not more or not more.center:
            return []
        # Screen width from the app's root node when exposed, otherwise from visible nodes only.
        root = next(
            (
                n
                for n in state.elements or ()
                if "application" in role(n).casefold() and n.bounds
            ),
            None,
        )
        right = (
            root.bounds[2]
            if root
            else max(
                (
                    n.bounds[2]
                    for n in state.elements or ()
                    if n.bounds and not n.hidden and not n.offscreen
                ),
                default=0,
            )
        )
        if not right:
            return []
        top = more.center[1] + 20
        bottom = top + 150
        map_button = find(state, "Back to automatic map")
        if map_button and map_button.center:
            bottom = min(bottom, map_button.center[1])
        return [
            " ".join(label(n).split())
            for n in state.elements or ()
            if not n.hidden
            and not n.offscreen
            and LABELS["text"].casefold() in role(n).casefold()
            and n.center
            and label(n).strip()
            and top < n.center[1] < bottom
            and abs(n.center[0] - right / 2) < 60
        ]

    def detail_headline(state, title):
        if not find(state, LABELS["more"], LABELS["button"]) or any(
            find(state, value)
            for value in (
                LABELS["latest"],
                LABELS["copy"],
                LABELS["transcripts"],
                "Dismiss context menu",
                LABELS["grabber"],
            )
        ):
            return None
        candidates = [
            value for value in header_texts(state) if overlap(value, title) >= 0.6
        ]
        return max(candidates, key=lambda value: overlap(value, title), default=None)

    def is_detail(state, title):
        return bool(detail_headline(state, title))

    def detail_page(title):
        state = ui()
        for attempt in range(7):
            if is_detail(state, title):
                return state
            if is_detail_controls(state) and header_texts(state):
                raise ScriptError(
                    "atc_event_changed",
                    f"Detail headline changed: expected {title!r}; found {header_texts(state)!r}",
                )
            if attempt < 6:
                time.sleep(0.5)
                state = ui()
        if is_detail_controls(state) and not header_texts(state):
            ctx.log.warning("headline not visible; identity verified at open")
            return state
        raise ScriptError(
            "atc_detail_missing",
            f"Expected detail {title!r}; visible texts: {texts(state)!r}",
        )

    def current_time():
        try:
            raw = call(device.time).strip()
            if raw.startswith('"'):
                raw = json.loads(raw)
            value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if value.tzinfo is None:
                raise ValueError("device time has no timezone")
            ctx.log.info("Captured timestamp from device")
            return value
        except Exception as exc:
            if fatal_device_error(exc):
                raise
            ctx.log.info(f"Device time unavailable ({exc}); using UTC now")
            return datetime.now(timezone.utc)

    def parse_list(state, captured):
        required(state, LABELS["latest"])
        rows = []
        pattern = re.compile(
            r"^([A-Z]{3}),\s*(.+? ago),\s*(?:[\d,]+ views,\s*)?(.*)$", re.I
        )
        for node in state.elements or ():
            match = pattern.fullmatch(label(node))
            if match and "button" in role(node).casefold():
                rows.append(
                    (
                        (node.center or (0, 0))[1],
                        dict(
                            airport_code=match[1],
                            relative_time=match[2],
                            event_title=match[3].strip(),
                            captured_at=captured,
                        ),
                    )
                )
        if not rows:
            raise ScriptError(
                "atc_event_list_missing",
                f"Missing event rows; visible texts: {texts(state)!r}",
            )
        return [row for _, row in sorted(rows, key=lambda item: item[0])][:3]

    def stable_list():
        def rows(state):
            return [
                label(n)
                for n in sorted(
                    state.elements or (), key=lambda n: (n.center or (0, 0))[1]
                )
                if "button" in role(n).casefold()
                and re.match(r"^[A-Z]{3},\s*.+? ago,", label(n), re.I)
                and not n.hidden
                and not n.offscreen
            ]

        previous = None
        for _ in range(12):
            state = ui()
            current = rows(state)
            if current and current == previous and find(state, LABELS["latest"]):
                return state
            previous = current
            time.sleep(0.5)
        raise ScriptError(
            "atc_list_unstable",
            f"Latest Events did not stabilize; visible texts: {texts(state)!r}",
        )

    def parse_transcript(state, caption, headline):
        from collections import Counter

        nodes = [
            n
            for n in state.elements or ()
            if LABELS["text"].casefold() in role(n).casefold()
            and label(n)
            and n.center
            and not n.hidden
            and not n.offscreen
        ]
        lines, calls, rows = [], [], []
        call = when = None
        for node in nodes:
            text = label(node).strip()
            x, y = node.center
            if y < 120:
                continue
            if x < 65 and re.fullmatch(r"[A-Z0-9]{2,10}", text):
                call, when = text, None
                calls.append(text)
            elif (
                call
                and x < 125
                and re.fullmatch(r"(?:.*\bago|\d{1,2}:\d{2}\s*[ap]m)", text, re.I)
            ):
                when = text
            elif x >= 125:
                lines.append(f"{call} {when}: {text}" if call and when else text)
                if call and when:
                    rows.append((call, text))
                call = when = None
        if not lines:
            raise ScriptError(
                "atc_transcript_missing",
                f"Missing transcript rows; visible texts: {texts(state)!r}",
            )

        def normal(text):
            return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

        captions = [normal(value) for value in caption]
        caption_matches = {
            call
            for call, message in rows
            for value in captions
            if len(value.split()) >= 2
            and (" " + value + " ") in (" " + normal(message) + " ")
        }
        if len(caption_matches) == 1:
            return "\n".join(lines), next(iter(caption_matches)), "caption"

        title = normal(headline)
        labels = set(calls)
        airline_names = {"delta": "DAL", "ups": "UPS"}
        matches = set()
        for call in labels:
            if call.startswith("N") and len(call) >= 5:
                registration = call[1:].lower()
                if re.search(
                    r"\b" + re.escape(registration) + r"\b", title
                ) or re.search(r"\b" + re.escape(call.lower()) + r"\b", title):
                    matches.add(call)
        for airline, prefix in airline_names.items():
            if not re.search(r"\b" + airline + r"\b", title):
                continue
            flight = re.search(r"\b" + airline + r"\s+(\d{2,5})\b", title)
            # 757 is the aircraft type in a verified UPS headline, not its flight number.
            number = flight.group(1) if flight and flight.group(1) != "757" else None
            candidates = {call for call in labels if call.startswith(prefix)}
            if number:
                matches.update(call for call in candidates if call == prefix + number)
            elif len(candidates) == 1:
                matches.update(candidates)
        if len(matches) == 1:
            return "\n".join(lines), next(iter(matches)), "headline"
        counts = Counter(calls).most_common()
        selected = (
            counts[0][0]
            if counts and (len(counts) == 1 or counts[0][1] > counts[1][1])
            else None
        )
        return "\n".join(lines), selected, "frequency" if selected else "none"

    def screenshot(budget):
        data = call(device.ui, screenshot=True).screenshot
        if data is None:
            raise ScriptError("atc_screenshot_missing", "No screenshot returned")
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
            image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            for quality in (70, 60, 50, 40, 30):
                data = io.BytesIO()
                image.save(data, format="JPEG", quality=quality, optimize=True)
                encoded = base64.b64encode(data.getvalue()).decode("ascii")
                if len(encoded) <= budget:
                    return encoded
        ctx.log.warning("Screenshot exceeds its JPEG budget at quality 30; omitted")
        errors.append("screenshot exceeds JPEG budget")
        return None

    def latest():
        for _ in range(5):
            state = ui()
            try:
                guard(state)
            except ScriptError as exc:
                if exc.code != "atc_foreground_changed":
                    raise
                time.sleep(1)
                continue
            # ATC briefly exposes only its logo while a sheet or map loads.
            for _ in range(12):
                if any(
                    find(state, value)
                    for value in (
                        LABELS["latest"],
                        LABELS["new"],
                        LABELS["close"],
                        LABELS["close_search"],
                    )
                ):
                    break
                time.sleep(0.5)
                state = ui()
            try:
                guard(state)
            except ScriptError as exc:
                if exc.code != "atc_foreground_changed":
                    raise
                continue
            if find(state, LABELS["latest"]):
                return state
            try:
                if find(state, LABELS["close_search"], LABELS["button"]):
                    tap_until(
                        LABELS["close_search"],
                        "home",
                        is_home,
                        is_search,
                        LABELS["button"],
                    )
                elif find(state, LABELS["new"], LABELS["text"]):
                    tap_until(
                        LABELS["new"],
                        LABELS["latest"],
                        lambda s: find(s, LABELS["latest"]),
                        is_home,
                        LABELS["text"],
                    )
                elif find(state, LABELS["close"], LABELS["button"]) and find(
                    state, LABELS["more"], LABELS["button"]
                ):
                    tap_until(
                        LABELS["close"],
                        LABELS["latest"],
                        is_latest,
                        is_detail_controls,
                        LABELS["button"],
                    )
                else:
                    ctx.log.info(
                        "Unexpected screen; force-closing ATC with stop_app/start_app"
                    )
                    try:
                        device.stop_app(app)
                    except Exception as exc:
                        if not transient(exc):
                            raise
                        ctx.log.info(
                            "transient stop_app; checking screen before recovery"
                        )
                        ui()
                        continue
                    start_atc()
            except ScriptError as exc:
                if exc.code != "atc_foreground_changed":
                    raise
                continue
            time.sleep(1)
        state = ui()
        if not find(state, LABELS["latest"]):
            try:
                required(state, LABELS["latest"])
            except ScriptError as exc:
                if exc.code != "atc_element_missing":
                    raise
                raise ScriptError(
                    "atc_latest_unavailable", f"Unable to reach Latest Events: {exc}"
                ) from exc
            state = ui()
        return state

    def swipe_sheet(expected_name, expect, source):
        return transition(
            LABELS["grabber"],
            expected_name,
            expect,
            source,
            lambda s: find(s, LABELS["grabber"], LABELS["button"]),
            action="swipe",
        )

    def read_copied_link():
        swipe_sheet("home", is_home, is_latest)
        state = tap_until(
            LABELS["search"], "search field", is_search, is_home, LABELS["button"]
        )
        transition(
            "search field",
            "Paste menu",
            lambda s: find(s, LABELS["paste"]),
            is_search,
            lambda s: next(
                (
                    n
                    for n in s.elements or ()
                    if LABELS["textfield"].casefold() in role(n).casefold()
                    and not n.hidden
                    and not n.offscreen
                ),
                None,
            ),
            action="long_press",
        )

        def pasted(s):
            return next(
                (
                    label(n)
                    for n in s.elements or ()
                    if "textfield" in role(n).casefold()
                    and re.fullmatch(r"https://atc\.com/\S+", label(n))
                ),
                None,
            )

        state = tap_until(LABELS["paste"], "URL in search field", pasted, is_search)
        link = pasted(state)
        tap_until(LABELS["close_search"], "home", is_home, is_search, LABELS["button"])
        return link

    errors = []
    captured = datetime.now(timezone.utc)
    events = []
    try:
        ctx.log.info("Opening ATC")
        require_budget()
        start_atc()
        latest()
        state = stable_list()
        captured = current_time()
        events = parse_list(state, captured)
    except ScriptError as exc:
        if exc.code not in (
            "atc_deadline",
            "atc_list_unstable",
            "atc_event_list_missing",
            "atc_navigation_failed",
            "atc_latest_unavailable",
        ):
            raise
        errors.append(str(exc))
    used_links = set()
    previous = ctx.state.previous if ctx.state.previous_schema == 1 else None
    history = (
        [value for value in previous.get("links", []) if isinstance(value, str)]
        if isinstance(previous, dict) and isinstance(previous.get("links"), list)
        else []
    )
    history = history[-50:]
    # Split equally across all anticipated screenshots; failed captures leave spare room.
    image_budget = (512 * 1024 - 64 * 1024) // max(1, 2 * len(events))
    for index, event in enumerate(events):
        t = time.monotonic()
        try:
            require_budget()
            ctx.log.info(f"Event {index + 1}: opening {event['event_title']}")
            latest()
            pattern = re.compile(
                r"^([A-Z]{3}),\s*(.+? ago),\s*(?:[\d,]+ views,\s*)?(.*)$", re.I
            )

            def row(s, index=index, event=event, pattern=pattern):
                if not find(s, LABELS["latest"]):
                    return None
                s = stable_list()
                matching = []
                for node in sorted(
                    s.elements or (), key=lambda item: (item.center or (0, 0))[1]
                ):
                    match = pattern.fullmatch(label(node))
                    if (
                        match
                        and "button" in role(node).casefold()
                        and not node.hidden
                        and not node.offscreen
                    ):
                        matching.append((node, match))
                if index >= len(matching):
                    raise ScriptError(
                        "atc_event_missing",
                        f"Event position {index + 1} no longer exists",
                    )
                node, match = matching[index]
                if (
                    normalized(match[1]) != normalized(event["airport_code"])
                    or overlap(match[3], event["event_title"]) < 0.6
                ):
                    raise ScriptError(
                        "atc_event_changed",
                        f'Event position {index + 1} changed: expected {event["airport_code"]} {event["event_title"]!r}; found {label(node)!r}',
                    )
                event["event_title"] = match[3].strip()
                return node, s

            detail = tap_until(
                event["event_title"],
                "event detail",
                lambda s, event=event: is_detail(s, event["event_title"]),
                is_latest,
                selector=row,
            )
            event["event_title"] = detail_headline(detail, event["event_title"])
            caption = [
                label(n)
                for n in detail.elements or ()
                if "button" in role(n).casefold() and re.search(r",\s+,", label(n))
            ]
            time.sleep(min(30, max(0, input.map_wait_s)))
            detail_page(event["event_title"])
            event["map_screenshot"] = screenshot(image_budget)
            ctx.log.info(
                f"Event {index + 1}: map captured after {time.monotonic() - t:.2f}s"
            )
            tap_until(
                LABELS["more"],
                "options menu",
                is_menu,
                is_detail_controls,
                LABELS["button"],
            )
            tap_until(LABELS["copy"], "event detail", is_detail_controls, is_menu)
            detail_page(event["event_title"])
            tap_until(
                LABELS["more"],
                "options menu",
                is_menu,
                is_detail_controls,
                LABELS["button"],
            )
            state = tap_until(
                LABELS["transcripts"], "transcript header", is_transcript, is_menu
            )
            event["transcript_text"], event["flight_call_sign"], rule = (
                parse_transcript(state, caption, event["event_title"])
            )
            ctx.log.info(f"Event {index + 1}: callsign rule={rule}")
            event["transcript_screenshot"] = screenshot(image_budget)
            swipe_sheet("event detail", is_detail_controls, is_transcript)
            tap_until(
                LABELS["close"],
                LABELS["latest"],
                is_latest,
                is_detail_controls,
                LABELS["button"],
            )
            link = read_copied_link()
            if link and (link in used_links or link in history):
                errors.append(f"event {index + 1}: duplicate or stale link")
                link = None
            event["event_link"] = link
            if link:
                used_links.add(link)
                history.append(link)
            ctx.log.info(f"Event {index + 1}: complete in {time.monotonic() - t:.2f}s")
        except Exception as exc:
            if fatal_device_error(exc):
                raise
            ctx.log.info(
                f"Event {index + 1}: failed after {time.monotonic() - t:.2f}s: {exc}"
            )
            errors.append(f"event {index + 1}: {exc}")
            if isinstance(exc, ScriptError) and exc.code == "atc_deadline":
                break
    output, placeholder_count = build_output(events, captured)
    if placeholder_count:
        ctx.log.warning(f"{placeholder_count} screenshot placeholder(s) used")
        errors.append(f"{placeholder_count} screenshot placeholder(s) used")
    try:
        ctx.state.save({"links": history[-50:]}, schema=1)
    except NotAvailableError:
        ctx.log.warning(
            "Run state unavailable: cross-run stale links cannot be detected"
        )
    if errors:
        ctx.partial("; ".join(errors)[:500])
    ctx.log.info(f"Foreground current_app_id calls: {foreground_calls}")
    ctx.log.info(f"Transient read retries: {transient_retries}")
    ctx.log.info(f"Run finished in {time.monotonic() - started:.2f}s")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--yes", action="store_true", help="Approve deployment (may charge)"
    )
    mode.add_argument(
        "--fake",
        action="store_true",
        help="Package locally without deploying (default)",
    )
    parser.add_argument("--device", help="Existing cloud iPhone ID; required to deploy")
    args = parser.parse_args()
    if args.yes:
        if not args.device:
            parser.error("--yes requires --device")
        deploy(__file__, device=args.device, yes=True)
    else:
        artifact = package(Path(__file__))
        print(f"Offline package validated: {artifact.declaration.name}")
