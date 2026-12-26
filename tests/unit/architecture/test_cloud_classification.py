"""Cloud extension and operator classifications are explicit and complete."""

import importlib
import inspect
import pkgutil

import mobilerun.core
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.core.credentials.dict import DictCredentials
from mobilerun.core.extensions import Extension
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.core.operator.base import Operator
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.phone_number.cloud import CloudPhoneNumber
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.core.proxy.cloud_rotating import CloudRotatingProxy
from mobilerun.core.proxy.cloud_socks5 import CloudSocks5Proxy
from mobilerun.macro.operator import MacroOperator


def test_cloud_defaults_and_local_classes():
    for cls in (Extension, Operator, DictCredentials, MacroOperator):
        assert cls.is_cloud is False


def test_cloud_classes():
    for cls in (
        CloudCredentials,
        CloudMailbox,
        CloudPhoneNumber,
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
        CloudAgentOperator,
    ):
        assert cls.is_cloud is True, cls.__name__


def test_cloud_mailbox_flags_are_independent():
    assert CloudMailbox.is_cloud is True
    assert CloudMailbox.cloud_native is False


def test_concrete_cloud_classes_are_classified():
    found = set()
    for module_info in pkgutil.walk_packages(
        mobilerun.core.__path__, mobilerun.core.__name__ + "."
    ):
        module = importlib.import_module(module_info.name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (
                cls.__module__ == module.__name__
                and cls.__name__.startswith("Cloud")
                and issubclass(cls, (Extension, Operator))
                and not inspect.isabstract(cls)
            ):
                found.add(cls)
                assert cls.is_cloud is True, f"{module.__name__}.{cls.__name__}"

    assert {
        CloudCredentials,
        CloudMailbox,
        CloudPhoneNumber,
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
        CloudAgentOperator,
    } <= found
