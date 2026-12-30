"""Clearcote: a patched Chromium that hands back a Playwright context.

`clearcote.launch()` starts the browser on a throwaway profile and returns a
Playwright `BrowserContext`, so the session class, the resource blocking and the
byte counters are the ones the other Chromium engines already use. Any
difference in its numbers comes from the browser and not from a second request
path.

**Only the open build is measured, and a licence key makes the engine refuse.**
The package decides which browser to start from the key: without one it starts
the open build it pins, with one it downloads and starts a different, licensed
build. The key can come from `CLEARCOTE_LICENSE_KEY` or `~/.clearcote/license.key`,
so a key left on a machine for another purpose would change the browser under
the same engine name. `check` reports it instead of running, and also reports
the offline key in `CLEARCOTE_OFFLINE_KEY`. `open` then launches the exact file
`check` approved with `license_fallback=False`, so no variable on the machine
can select another build in between.

**`geoip` is always passed.** The package turns alignment on by default, looking
up the exit address and setting the timezone and language from it. Left unset,
every row would be aligned while saying it was not. It is False unless the
runner asks, and when asked it is True rather than unset, because True raises if
the lookup fails and unset only warns and launches unaligned. The lookup needs a
location database of about 52 MB. The first aligned session of a process waits
for it before launching, because the package's own 20 s budget can end before a
first download does.

**The headless browser does not announce itself**, so headless and headful rows
send the same `Chrome/...` token. A server without a GPU still renders WebGL in
software in both modes.

The package's own limits, which matter to a probe and not to `fetch` or
`search`: `page.set_content()` does not return, and `console` and `pageerror`
events are not delivered.
"""
import os
import sys
from contextlib import contextmanager

from .. import providers, proxy
from .base import EngineUnavailable
from .base import humanize_mode as _humanize_mode
from .chromium import ChromiumSession, _package_version

# How long the first aligned session waits for the location database.
GEO_DATABASE_WAIT_S = 180


class ClearcoteEngine:
    """Clearcote over the open Chromium build its package pins."""

    name = "clearcote"
    supports_blocking = True
    supports_headful = True
    supports_geo_align = True
    # The package resolves the exit itself, so it takes a boolean, not a zone.
    supports_geoip = True
    # "engine" is the package's own mover, "trueman" the one in
    # `nmbench.pointer`. Alternatives, never both: see `open`.
    humanize_modes = frozenset({"off", "engine", "trueman"})
    runs_script = True
    supports_typing = True
    # Takes proxy credentials directly, in Playwright's own shape.
    needs_relay = False
    # Not wired up and not tested through one, so not claimed.
    accepts_relay = False
    # The patched binary is the engine. On a stock Chrome only the launcher
    # would be left, under the same name.
    supports_chrome_binary = False
    _geo_prepared = False

    @staticmethod
    def _installed() -> str:
        """The pinned open build on disk, or None. Never downloads."""
        from clearcote.download import list_cached_builds
        from clearcote.release import platform_release
        pinned = platform_release()
        if not pinned:
            return None
        for build in list_cached_builds():
            if build["tag"] == pinned["tag"] and os.path.exists(build["path"]):
                return build["path"]
        return None

    @classmethod
    def _prepare_geo(cls, proxy_cfg) -> None:
        """Fetch the location database, once per process and on a longer budget.

        The lookup goes through the session's proxy, as the launch's own does,
        so the host's address is not sent to an address service.

        A lookup that fails is left to `launch`, which raises for that session
        only. It is not EngineUnavailable, which would drop the engine for the
        whole run over one slow download.
        """
        if cls._geo_prepared:
            return
        from clearcote.geoip import resolve_geo
        print("clearcote: preparing the location database (about 52 MB on the "
              f"first run, up to {GEO_DATABASE_WAIT_S} s)", file=sys.stderr)
        cls._geo_prepared = bool(resolve_geo(
            proxy_cfg, quiet=True, timeout=GEO_DATABASE_WAIT_S))

    @classmethod
    def check(cls) -> str:
        try:
            import clearcote
        except ImportError:
            return ("clearcote is not installed, so this engine cannot run: "
                    "pip install clearcote")
        try:
            if os.environ.get("CLEARCOTE_OFFLINE_KEY"):
                return ("a Clearcote offline key is set on this machine, and "
                        "it belongs to the licensed build. Unset "
                        "CLEARCOTE_OFFLINE_KEY for the run")
            if clearcote.resolve_license_key():
                return ("a Clearcote licence key is set on this machine, so "
                        "launch() would start the licensed build and the rows "
                        "would not describe the open one. Unset "
                        "CLEARCOTE_LICENSE_KEY and move "
                        "~/.clearcote/license.key away for the run")
            # Checked here because the first launch would otherwise download
            # about 133 MB inside the elapsed time of whichever cell came first.
            if not cls._installed():
                return ("clearcote has no browser binary: run "
                        "python -c \"import clearcote; "
                        "clearcote.ensure_binary()\"")
        except Exception as exc:
            return f"clearcote could not report its binary: {exc}"
        return None

    @classmethod
    def version(cls) -> str:
        return f"clearcote {_package_version('clearcote')} / open build"

    @contextmanager
    def open(self, *, direct: bool = False, params: dict = None,
             preset: str = "light", headless: bool = True,
             humanize="off", hand_rng=None, geoip: bool = False,
             ready_timeout_ms: int = 8000, store=None, provider=None,
             **ignored):
        unavailable = self.check()
        if unavailable:
            raise EngineUnavailable(unavailable)
        # The direct arm has no exit, so alignment would be taken from the
        # operator's own address and the row would still be labelled aligned.
        if geoip and direct:
            raise EngineUnavailable(
                "geo alignment reads the exit address, and the direct arm has "
                "no exit: the row would claim an alignment taken from this "
                "machine's own address. Run the aligned arm through the pool.")

        import clearcote

        params = params or {}
        provider = None if direct else (provider or providers.load())
        proxy_cfg = None if direct else proxy.proxy_dict(provider=provider,
                                                        **params)
        # Under "trueman" the package's own cursor stays off, or two models
        # would drive one path.
        humanize = _humanize_mode(humanize)
        if geoip:
            self._prepare_geo(proxy_cfg)
        context = clearcote.launch(headless=headless, proxy=proxy_cfg,
                                   executable_path=self._installed(),
                                   license_fallback=False,
                                   geoip=bool(geoip),
                                   humanize=humanize == "engine",
                                   cloud=False, docker=False)
        try:
            browser = context.browser
            build = browser.version if browser else "unknown"
            yield ChromiumSession(
                context, label=self.name, preset=preset, direct=direct,
                params=params, headless=headless, humanize=humanize,
                version=f"{build} / {self.version()}",
                ready_timeout_ms=ready_timeout_ms, store=store,
                hand_rng=hand_rng, provider=provider)
        finally:
            context.close()
