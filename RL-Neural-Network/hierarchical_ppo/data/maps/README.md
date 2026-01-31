Maps folder: downloader and conversion notes

Files:
- `city-maps-downloader.py`: helper to scrape and download city OSM/SUMO packages from mobilitysimlab.com. Place it where you prefer and run it to populate subfolders under this maps directory.

Conversion to SUMO:
1. Ensure SUMO is installed and `SUMO_HOME` environment variable is set (or `netconvert`/`duarouter` available on PATH).
2. Use the converter script added to the repo:

   ```powershell
   pixi run python tools\sumo\convert_pbf_to_sumo.py --input-dir "RL Neural Network\maps" --out-dir "sumo_converted" --generate-routes
   ```

3. The script will create a subfolder under `sumo_converted/` for each `.pbf` (named by stem). Each folder may contain:
   - `*.net.xml` (SUMO network)
   - `*.trips.xml` (generated trips)
   - `*.rou.xml` (compiled routes)
   - `*.sumocfg` (basic config referencing the net + routes)

Notes:
- For RL training you may want to tune `randomTrips.py` parameters (period, trip lengths, vehicle types) to match your environment expectations.
- If your RL setup expects traffic light objects (TLS), the converter uses `--tls.guess` to try to create them, but manual adjustments may be required.
- The converter is intentionally conservative. I can extend it to automatically patch/annotate TLS, generate sensors, or produce training-ready config files for `sumo-rl`.
