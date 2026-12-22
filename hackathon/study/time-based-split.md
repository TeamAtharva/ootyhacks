# Time-based train/test split

- Train on the oldest data, tune on the next period, test once on the newest.
- Random splits leak: neighbouring days and cells are near copies of each other.
- Build features only from what was known at prediction time, such as forecast or past weather.

**Summary:** Splitting by time mimics real use. Holding out an area as well shows whether the model travels.
