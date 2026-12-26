"""Cloud extension and operator classifications are explicit and complete."""

import importlib
import inspect
import pkgutil

import mobilerun.core
from mobilerun.core.extensions import Extension
from mobilerun.core.operator.base import Operator
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.macro.operator import MacroOperator


def test_cloud_defaults_and_local_classes():
    for cls in (Extension, Operator, MacroOperator):
        assert cls.is_cloud is False


def test_only_the_vault_provides_legacy_cloud_task_inputs() -> None:
    from mobilerun.core.credentials import (
        CloudCredentials,
        DictCredentials,
        EnvCredentials,
        FileCredentials,
    )
    from mobilerun.core.mailbox import CloudMailbox
    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.core.proxy import (
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
    )

    for cls in (
        CloudCredentials,
        DictCredentials,
        EnvCredentials,
        FileCredentials,
        CloudMailbox,
        CloudPhoneNumber,
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
    ):
        assert cls.is_cloud is False, cls.__name__
        assert cls.cloud_native is (cls is CloudCredentials), cls.__name__


def test_only_the_cloud_operator_is_eligible_for_hosted_scripts() -> None:
    hosted = set()
    for module_info in pkgutil.walk_packages(
        mobilerun.core.__path__, mobilerun.core.__name__ + "."
    ):
        module = importlib.import_module(module_info.name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            defined_here = cls.__module__ == module.__name__
            if not defined_here or inspect.isabstract(cls):
                continue
            if issubclass(cls, (Extension, Operator)):
                assert isinstance(cls.is_cloud, bool), cls.__name__
                if cls.is_cloud:
                    hosted.add(cls)

    assert hosted == {CloudAgentOperator}
