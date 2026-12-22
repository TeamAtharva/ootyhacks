# OR-Tools routing

- Model crews as vehicles, bases as depots and at-risk cells as stops with travel times.
- Capacities and time windows express water limits and arrival-before-fire deadlines.
- Penalties for skipped stops let the solver drop low-priority cells; set a solver time limit.

**Summary:** Turn the burn map into priorities and deadlines, then let the solver pick who goes where. Keep a greedy plan as baseline and fallback.
