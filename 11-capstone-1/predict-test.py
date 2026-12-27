import json
import requests

url = "http://localhost:9696/predict"

payloads = [
    {
        "label": "2020 Toyota Midsize Hybrid (expected ~45-55 MPG)",
        "data": {
            "make": "Toyota", "year": 2020, "VClass": "Midsize Cars",
            "drive": "Front-Wheel Drive", "trany": "Automatic (S6)",
            "displ": 2.5, "cylinders": 4.0, "fuelType1": "Regular Gasoline",
            "mpgData": "N", "is_hybrid": True, "is_manual": False, "is_turbo": False,
        },
    },
    {
        "label": "2020 Toyota Midsize Non-Hybrid (expected ~30-35 MPG)",
        "data": {
            "make": "Toyota", "year": 2020, "VClass": "Midsize Cars",
            "drive": "Front-Wheel Drive", "trany": "Automatic (S6)",
            "displ": 2.5, "cylinders": 4.0, "fuelType1": "Regular Gasoline",
            "mpgData": "N", "is_hybrid": False, "is_manual": False, "is_turbo": False,
        },
    },
    {
        "label": "2020 Ford Pickup 4WD V8 (expected ~15-18 MPG)",
        "data": {
            "make": "Ford", "year": 2020, "VClass": "Standard Pickup Trucks 4WD",
            "drive": "4-Wheel Drive", "trany": "Automatic (S10)",
            "displ": 5.0, "cylinders": 8.0, "fuelType1": "Regular Gasoline",
            "mpgData": "N", "is_hybrid": False, "is_manual": False, "is_turbo": False,
        },
    },
]

for p in payloads:
    r = requests.post(url, json=p["data"])
    print(f"\n=== {p['label']} ===")
    print("Status:", r.status_code)
    print("Response:", json.dumps(r.json(), indent=2))