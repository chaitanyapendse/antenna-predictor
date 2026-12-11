Run locally:
pip install -r requirements.txt
python app.py

Add a new antenna:
1. Copy antennas/dgs.py to antennas/<name>.py and change ID, NAME, data, predict()
2. Add the module in antennas/__init__.py REGISTRY list
