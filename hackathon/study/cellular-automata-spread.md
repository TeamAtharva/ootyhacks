# Cellular automata fire spread (Rothermel idea)

- The land is a grid; each cell is unburnt, burning or burnt.
- A burning cell ignites a neighbour with a probability raised by downwind direction, uphill slope and dry, plentiful fuel.
- Rothermel's model estimates surface spread rate from fuel, moisture, wind and slope. We borrow those factors, not the full equations.

**Summary:** Run the grid many times with random draws to get a burn probability map, and say clearly that it is a simplified, uncalibrated model until tested.
