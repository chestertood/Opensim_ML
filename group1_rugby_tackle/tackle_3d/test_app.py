"""Headless check of app.py (needs trained models in outputs/ml2/models): python test_app.py"""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=60).run()
assert not at.exception, at.exception
assert len(at.metric) >= 7, len(at.metric)
at.segmented_control(key="n").set_value(3).run()          # 3 tacklers
assert not at.exception, at.exception
assert len(at.selectbox) == 3
at.slider(key="sp1").set_value(2.0).run()            # slow tackler 1 ...
at.slider(key="ang1").set_value(180).run()           # ... from behind -> unreachable warning
assert not at.exception and any("can't reach" in w.value for w in at.warning), [w.value for w in at.warning]
print("app test ok:", len(at.metric), "metrics")
