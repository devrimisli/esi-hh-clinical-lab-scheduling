# Raw data schema

The first pipeline script expects a raw Excel file at:

```text
data/raw/data.xlsx
```

## Required columns

| Column | Meaning |
|---|---|
| `ORNEKNO` | Sample identifier |
| `TUP_ADI` | Tube type/name |
| `LAB_KABUL_TARIHI` | Laboratory acceptance timestamp |
| `CALISMA_TARIHI` | Work/start timestamp used in timestamp-derived service-time proxy construction |
| `UZMAN_ONAY_TARIHI` | Expert approval/completion timestamp |
| `CIHAZ` | Observed analyser/device |
| `ACIL` | Urgent indicator; values such as `E/H`, `YES/NO`, `1/0` are normalized |
| `YATAN` | Inpatient indicator; values such as `E/H`, `YES/NO`, `1/0` are normalized |
| `REDEDILDI` | Rejection indicator; rejected rows are excluded |

## Optional columns

| Column | Meaning |
|---|---|
| `KAN_ALMA_TARIHI` | Blood collection timestamp |
| `TEST_ADI` | Test name |
| `SERVIS_POL` | Service/polyclinic |
| `UNITE_ADI` | Unit name |

## Privacy note

Do not commit raw patient, sample, or institutional operational data to the public repository.
