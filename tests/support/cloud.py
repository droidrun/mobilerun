"""Default request arguments forwarded by Core's SDK handles to the wire client."""

from mobilerun_sdk import not_given

REQUEST_DEFAULTS = {
    "extra_headers": None,
    "extra_query": None,
    "extra_body": None,
    "timeout": not_given,
}
