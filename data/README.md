# Dataset

For this project, I used the MIT-BIH Arrhythmia Database, available through PhysioNet.
The database contains 48 ECG recordings sampled at 360 Hz, along with reference heartbeat annotations.

## Download

Official dataset:
https://physionet.org/content/mitdb/1.0.0/

To download it directly using Python:

```python
import wfdb

wfdb.dl_database("mitdb", dl_dir="data")
```

Run this command from the root directory of the project.
The downloaded ECG recordings and annotation files should be placed in the `data/` directory.

## Reference

Moody, G. B., & Mark, R. G. (2001).
The impact of the MIT-BIH Arrhythmia Database.
IEEE Engineering in Medicine and Biology Magazine, 20(3), 45–50.

DOI: 10.1109/51.932724
