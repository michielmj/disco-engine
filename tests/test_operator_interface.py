"""
What operators type, pinned (requirement 01, rule 4): every ``config.toml`` key,
the environment names, and the options of the commands.

The lists are written out on purpose. A key or option added or renamed fails
here: the rule asks for that.
"""

import os
import re
from importlib.metadata import distribution

import pytest
from pydantic import BaseModel, ValidationError

from disco.__main__ import main as disco_main
from disco.cli.server import main as server_main
from disco.config import AppSettings, clear_settings_cache, get_settings

# Every setting, with a value that differs from its default. "{dir}" stands for an
# existing directory.
SETTINGS = {
    "app_name": "pinned",
    "grace_s": 7,
    "debug": True,
    "logging.loglevel": "ERROR",
    "logging.format": "pinned",
    "grpc.bind_host": "pinned",
    "grpc.timeout_s": 7.5,
    "grpc.max_workers": 7,
    "grpc.grace_s": 7.5,
    "grpc.max_send_message_bytes": 7,
    "grpc.max_receive_message_bytes": 7,
    "grpc.keepalive_time_s": 7.5,
    "grpc.keepalive_timeout_s": 7.5,
    "grpc.keepalive_permit_without_calls": True,
    "grpc.compression": "gzip",
    "grpc.promise_retry_delays_s": [7.5],
    "grpc.promise_retry_max_window_s": 7.5,
    "grpc.loglevel": "ERROR",
    "zookeeper.hosts": "pinned:1",
    "zookeeper.chroot": "/pinned",
    "zookeeper.default_group": "pinned",
    "zookeeper.connection_timeout_s": 7.5,
    "zookeeper.max_retries": 7,
    "zookeeper.retry_delay_s": 7.5,
    "zookeeper.auth_scheme": "digest",
    "zookeeper.auth_credentials": "pinned",
    "zookeeper.use_tls": True,
    "zookeeper.ca_cert": "pinned",
    "zookeeper.client_cert": "pinned",
    "zookeeper.client_key": "pinned",
    "zookeeper.loglevel": "ERROR",
    "database.dialect": "sqlite",
    "database.driver": "pysqlite",
    "database.host": "pinned",
    "database.port": 7,
    "database.database": "pinned",
    "database.username": "pinned",
    "database.password": "pinned",
    "database.sqlite_path": "pinned.db",
    "database.default_schema": "pinned",
    "database.pool_size": 7,
    "database.max_overflow": 7,
    "database.pool_pre_ping": False,
    "database.loglevel": "ERROR",
    "serialization.protocol": 2,
    "data_logger.path": "{dir}",
    "data_logger.ring_bytes": 7,
    "data_logger.rotate_bytes": 7,
    "data_logger.zstd_level": 7,
    "data_logger.loglevel": "ERROR",
    "model.plugin": "pinned",
    "model.dev_import_root": "{dir}",
    "model.model_yml": "pinned.yml",
    "orchestrator.launch_timeout_s": 7.5,
}
# Only one of model.plugin, .package and .path may be set, and plugin has a
# default: setting either of these is refused, which shows that it is read.
ALTERNATIVE_MODEL_SOURCES = {"model.package": "pinned", "model.path": "{dir}"}


def keys_of(model: type[BaseModel], prefix: str = "") -> set[str]:
    keys = set()
    for name, field in model.model_fields.items():
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            keys |= keys_of(annotation, f"{prefix}{name}.")
        else:
            keys.add(prefix + name)
    return keys


def plain(value: object) -> object:
    """A setting's value as it was written: a path as text, a secret revealed."""
    if hasattr(value, "get_secret_value"):
        return value.get_secret_value()
    return str(value) if isinstance(value, os.PathLike) else value


def read(settings: AppSettings, key: str) -> object:
    value: object = settings
    for part in key.split("."):
        value = getattr(value, part)
    return plain(value)


def literal(value: object) -> str:
    """One value as TOML and JSON both write it."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return "'" + value + "'"
    return repr(value)


@pytest.fixture
def clean_machine(tmp_path, monkeypatch):
    """No ``.env``, config file, secrets or ``DISCO_`` variable of this machine."""
    for name in list(os.environ):
        if name.upper().startswith("DISCO_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "secrets").mkdir()
    clear_settings_cache()
    yield tmp_path
    clear_settings_cache()


def test_the_settings_are_the_pinned_ones():
    assert keys_of(AppSettings) == set(SETTINGS) | set(ALTERNATIVE_MODEL_SOURCES)


def test_every_key_is_read_from_config_toml(clean_machine):
    values = {k: str(clean_machine) if v == "{dir}" else v for k, v in SETTINGS.items()}
    sections: dict[str, list[str]] = {}
    for key, value in values.items():
        section, _, name = key.rpartition(".")
        sections.setdefault(section, []).append(f"{name} = {literal(value)}")
    text = "\n".join(
        "\n".join([f"[{section}]" if section else "", *lines]) for section, lines in sorted(sections.items())
    )
    (clean_machine / "config.toml").write_text(text, encoding="utf-8")

    settings = get_settings(_secrets_dir=clean_machine / "secrets")

    assert {key: read(settings, key) for key in values} == values
    for key, value in ALTERNATIVE_MODEL_SOURCES.items():
        section, name = key.split(".")
        value = str(clean_machine) if value == "{dir}" else value
        (clean_machine / "config.toml").write_text(f"[{section}]\n{name} = '{value}'\n", encoding="utf-8")
        clear_settings_cache()
        with pytest.raises(ValidationError, match="Exactly one of"):
            get_settings(_secrets_dir=clean_machine / "secrets")


def environment_name(key: str) -> str:
    return "DISCO_" + key.replace(".", "__").upper()


def test_every_key_is_read_from_its_environment_name(clean_machine, monkeypatch):
    values = {k: str(clean_machine) if v == "{dir}" else v for k, v in SETTINGS.items()}
    for key, value in values.items():
        text = value if isinstance(value, str) else literal(value)
        monkeypatch.setenv(environment_name(key), text)

    settings = AppSettings(_secrets_dir=clean_machine / "secrets")

    assert {key: read(settings, key) for key in values} == values
    for key, value in ALTERNATIVE_MODEL_SOURCES.items():
        with monkeypatch.context() as patch:
            patch.setenv(environment_name(key), str(clean_machine) if value == "{dir}" else value)
            with pytest.raises(ValidationError, match="Exactly one of"):
                AppSettings(_secrets_dir=clean_machine / "secrets")


SERVER_OPTIONS = {
    "-h",
    "--help",
    "--group",
    "--workers",
    "--ports",
    "--bind-host",
    "--grace-s",
    "--orchestrator",
    "--no-orchestrator",
    "--config-file",
    "--loglevel",
}


@pytest.mark.parametrize(
    "command, argv, options",
    [
        (disco_main, ["--help"], {"-h", "--help"}),
        (disco_main, ["server", "--help"], SERVER_OPTIONS),
        (server_main, ["--help"], SERVER_OPTIONS),
    ],
    ids=["disco", "disco server", "disco-server"],
)
def test_the_commands_take_the_pinned_options(command, argv, options, capsys, monkeypatch):
    # The layout of argparse's help differs between Pythons: compare option names only.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "0")

    with pytest.raises(SystemExit) as stop:
        command(argv)

    help_text = capsys.readouterr().out
    assert stop.value.code == 0
    assert set(re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", help_text)) == options
    if command is disco_main and argv == ["--help"]:
        assert re.findall(r"\{([^}]*)\}", help_text)[0].split(",") == ["server"]


def test_the_commands_keep_their_names():
    entry_points = distribution("disco-engine").entry_points
    commands = {ep.name: ep for ep in entry_points if ep.group == "console_scripts"}

    assert set(commands) == {"disco", "disco-server"}
    assert all(callable(ep.load()) for ep in commands.values())
