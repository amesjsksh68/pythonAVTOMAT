"""Hypothesis settings for the property tests."""

from hypothesis import settings

# No per-example deadline: scheduler examples spin a fresh event loop and cron examples
# may search years ahead, so on a slow CI runner an example occasionally takes longer
# than the default 200 ms. That is noise, not a bug; a flaky deadline would hide real
# failures behind reruns. print_blob lets a CI failure be replayed locally exactly.
settings.register_profile("taskflow", deadline=None, print_blob=True)
settings.load_profile("taskflow")
