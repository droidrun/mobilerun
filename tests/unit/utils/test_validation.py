"""Shared resource validation remains independent of cloud clients."""

import pytest

from mobilerun.errors.base import InvalidParameter
from mobilerun.utils.validation import validate_id, validate_timeout


@pytest.mark.parametrize(
    "validator,args",
    [
        (validate_id, (" ", "id")),
        (validate_timeout, (float("inf"),)),
    ],
)
def test_invalid_values_rejected(validator, args):
    with pytest.raises(InvalidParameter):
        validator(*args)
