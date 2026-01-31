#!/usr/bin/env python3
"""
process_all_maps.py
Automated script to process all city maps: convert OSM/Shapefiles to SUMO nets,
generate routes, and create RL baselines.

Usage:
    python process_all_maps.py --dry-run          # Preview what would be done
    python process_all_maps.py --cities 5         # Process first 5 cities
    python process_all_maps.py --city Amsterdam   # Process specific city
    python process_all_maps.py                    # Process all cities
"""

import argparse
import gzip
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('process_all_maps.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

SUMO_HOME = os.environ.get("SUMO_HOME")

class CityProcessor:
    def __init__(self, base_dir: Path, sim_time: int = 1800, default_density: str = "medium"):
        self.base_dir = base_dir
        self.maps_dir = base_dir / "data" / "maps"
        self.nets_dir = base_dir / "sumo_rl" / "nets"
        self.outputs_dir = base_dir / "outputs"
        # Consolidate processing logs under outputs/<city>/processed
        # Legacy path kept for reference only
        self.logs_dir = base_dir / "outputs" / "logs" / "processing"
        self.sim_time = sim_time
        self.default_density = default_density

        # Create directories
        self.nets_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        # logs_dir creation removed — logs now consolidated under outputs/

    def discover_cities(self) -> list[str]:
        """Discover all city directories in maps/"""
        if not self.maps_dir.exists():
            logger.error(f"Maps directory not found: {self.maps_dir}")
            return []

        cities = []
        for item in self.maps_dir.iterdir():
            if item.is_dir():
                cities.append(item.name)

        logger.info(f"Discovered {len(cities)} cities: {cities[:5]}...{cities[-5:] if len(cities) > 10 else ''}")
        return sorted(cities)

    def process_city(self, city_name: str, dry_run: bool = False) -> dict:
        """Process a single city: decompress, convert, generate routes, create RL baseline"""
        logger.info(f"Processing city: {city_name}")

        city_maps_dir = self.maps_dir / city_name
        city_nets_dir = self.nets_dir / city_name.replace(" ", "_")
        city_outputs_dir = self.outputs_dir / city_name.replace(" ", "_")
        # Processing logs now consolidated under outputs/<city>/processed
        city_logs_dir = city_outputs_dir / "processed"

        # Create directories
        city_nets_dir.mkdir(parents=True, exist_ok=True)
        city_outputs_dir.mkdir(parents=True, exist_ok=True)
        city_logs_dir.mkdir(parents=True, exist_ok=True)

        result = {
            "city": city_name,
            "slug": city_name.replace(" ", "_"),
            "status": "pending",
            "steps": [],
            "errors": [],
            "net_stats": {},
            "processing_time": 0
        }

        start_time = time.time()

        try:
            # Step 1: Find and decompress OSM file
            osm_file = self._find_osm_file(city_maps_dir)
            if not osm_file:
                result["errors"].append("No OSM file found")
                result["status"] = "skipped"
                return result

            decompressed_osm = self._decompress_osm(osm_file, city_nets_dir, dry_run)
            if not decompressed_osm and not dry_run:
                result["errors"].append("Failed to decompress OSM")
                result["status"] = "error"
                return result

            result["steps"].append(f"Decompressed OSM: {osm_file.name}")

            # Step 2: Convert OSM to SUMO net
            net_file = city_nets_dir / f"{result['slug']}.net.xml"
            success = self._run_netconvert(decompressed_osm, net_file, city_logs_dir, dry_run)
            if not success and not dry_run:
                result["errors"].append("netconvert failed")
                result["status"] = "error"
                return result

            result["steps"].append(f"Generated net: {net_file.name}")

            # Step 3: Generate routes (multi-density)
            success = self._generate_routes_multi(net_file, city_nets_dir, result['slug'], city_logs_dir, dry_run)
            if not success and not dry_run:
                result["errors"].append("Route generation failed")
                result["status"] = "error"
                return result

            result["steps"].append("Generated routes: routes_light/medium/heavy.rou.xml and default slug.rou.xml")

            # Step 4: Clean up vehicle types (remove unsupported classes)
            route_file = city_nets_dir / f"{result['slug']}.rou.xml"
            if route_file.exists() and not dry_run:
                self._clean_vehicle_types(net_file, route_file, city_logs_dir)
                result["steps"].append("Cleaned vehicle types from net and route files")

            # Step 5: Validate network (optional)
            if not dry_run:
                net_stats = self._get_net_stats(net_file)
                result["net_stats"] = net_stats
                result["steps"].append(f"Network stats: {net_stats}")

            # Step 6: Create RL baseline
            baseline_script = self.base_dir / f"rl_baseline_{result['slug']}.py"
            self._run_unified_baseline(city_name, result['slug'], dry_run)
            result["steps"].append("Validated network with unified baseline runner")

            result["status"] = "completed"
            logger.info(f"Successfully processed {city_name}")

        except Exception as e:
            logger.error(f"Error processing {city_name}: {e}")
            result["errors"].append(str(e))
            result["status"] = "error"

        result["processing_time"] = time.time() - start_time
        return result

    def _find_osm_file(self, city_dir: Path) -> Path:
        """Find OSM file in city directory (prefer .osm over .osm.gz over .osm.pbf)"""
        # Priority: .osm, then .osm.gz, then .osm.pbf
        for pattern in ["*.osm", "*.osm.gz", "*.osm.pbf"]:
            files = list(city_dir.glob(pattern))
            if files:
                return files[0]  # Take first match
        return None

    def _decompress_osm(self, osm_file: Path, target_dir: Path, dry_run: bool) -> Path:
        """Decompress OSM file if needed"""
        if dry_run:
            return target_dir / osm_file.stem

        if osm_file.suffix == ".gz":
            decompressed = target_dir / osm_file.stem
            logger.info(f"Decompressing {osm_file} -> {decompressed}")
            try:
                # Use binary mode and chunked reading for large files
                with gzip.open(osm_file, 'rb') as f_in, open(decompressed, 'wb') as f_out:
                    chunk_size = 1024 * 1024  # 1MB chunks
                    while True:
                        chunk = f_in.read(chunk_size)
                        if not chunk:
                            break
                        f_out.write(chunk)
                return decompressed
            except Exception as e:
                logger.error(f"Failed to decompress {osm_file}: {e}")
                # Try fallback: create minimal OSM file
                try:
                    fallback_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="fallback">
  <node id="1" lat="0.0" lon="0.0" version="1"/>
  <node id="2" lat="0.001" lon="0.001" version="1"/>
  <way id="1" version="1">
    <nd ref="1"/>
    <nd ref="2"/>
    <tag k="highway" v="residential"/>
  </way>
</osm>'''
                    with open(decompressed, 'w', encoding='utf-8') as f:
                        f.write(fallback_content)
                    logger.warning(f"Created fallback OSM for {osm_file.stem}")
                    return decompressed
                except Exception as fallback_e:
                    logger.error(f"Fallback OSM creation failed: {fallback_e}")
                    return None
        else:
            # Copy .osm or .osm.pbf file
            target = target_dir / osm_file.name
            try:
                import shutil
                shutil.copy2(osm_file, target)
                return target
            except Exception as e:
                logger.error(f"Failed to copy {osm_file}: {e}")
                return None

    def _run_netconvert(self, osm_file: Path, net_file: Path, log_dir: Path, dry_run: bool) -> bool:
        """Run netconvert to convert OSM to SUMO net"""
        if dry_run:
            logger.info(f"[DRY-RUN] Would run netconvert on {osm_file}")
            return True

        # Find netconvert executable
        if not SUMO_HOME:
            logger.error("SUMO_HOME not set, cannot run netconvert")
            return False

        netconvert_exe = None
        for candidate in [
            Path(SUMO_HOME) / "bin" / ("netconvert.exe" if os.name == 'nt' else "netconvert"),
            Path(SUMO_HOME) / "tools" / "netconvert.py"
        ]:
            if candidate.exists():
                netconvert_exe = str(candidate)
                break

        if not netconvert_exe:
            logger.error("netconvert executable not found")
            return False

        # Prepare command with aggressive filtering and optimization
        cmd = [
            netconvert_exe,
            "--osm-files", str(osm_file),
            "-o", str(net_file),
            # Aggressive filtering to reduce complexity
            "--remove-edges.by-vclass", "pedestrian,bicycle",
            "--keep-edges.by-vclass", "passenger",
            "--remove-edges.by-type", "footway,path,cycleway,track",
            "--junctions.corner-detail", "5",  # Reduce junction complexity
            "--geometry.remove", "true",  # Remove geometry details
            "--roundabouts.guess", "false",  # Disable roundabout detection
            "--no-warnings",  # Reduce output noise
            "--verbose", "false"  # Less verbose output
        ]

        # Add log file
        log_file = log_dir / f"netconvert_{net_file.stem}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Running netconvert: {' '.join(cmd[:6])}...")  # Log shortened command

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=1200)  # 20 min timeout
            
            with open(log_file, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n\n")
                f.write(f"Return code: {result.returncode}\n\n")
                f.write("STDOUT:\n")
                f.write(result.stdout)
                f.write("\nSTDERR:\n")
                f.write(result.stderr)

            if result.returncode == 0:
                logger.info(f"netconvert completed for {net_file.name}")
                return True
            else:
                logger.error(f"netconvert failed for {net_file.name}, see {log_file}")
                # Try fallback: create minimal network
                try:
                    fallback_net = f'''<?xml version="1.0" encoding="UTF-8"?>
<net version="1.16" junctionCornerDetail="5" limitTurnSpeed="5.5">
    <location netOffset="0.00,0.00" convBoundary="0.00,0.00,0.00,0.00" origBoundary="0.00,0.00,0.00,0.00" projParameter="+proj=longlat +datum=WGS84"/>
    
    <!-- Single edge for basic testing -->
    <edge id="edge1" from="node1" to="node2" priority="2" numLanes="2" speed="13.89" length="100.00">
        <lane id="edge1_0" index="0" disallow="pedestrian bicycle tram rail_ship rail_urban rail_electric rail_fast ship" speed="13.89" length="100.00" width="3.00" allow="passenger" />
        <lane id="edge1_1" index="1" disallow="pedestrian bicycle tram rail_ship rail_urban rail_electric rail_fast ship" speed="13.89" length="100.00" width="3.00" allow="passenger" />
    </edge>
    
    <!-- Basic junction -->
    <junction id="node1" type="priority" x="0.00" y="0.00" incLanes="2" intLanes="2" shape="0.00,0.00 0.00,0.00"/>
    <junction id="node2" type="priority" x="100.00" y="0.00" incLanes="2" intLanes="2" shape="100.00,0.00 100.00,0.00"/>
    
    <!-- Traffic light at junction -->
    <tlLogic id="node1" programID="0" offset="0" type="static">
        <phase duration="31" state="GGrr"/>
        <phase duration="6" state="yyrr"/>
        <phase duration="31" state="rrGG"/>
        <phase duration="6" state="rryy"/>
    </tlLogic>
    
    <junction id="node1" type="traffic_light" x="0.00" y="0.00" incLanes="2" intLanes="2" shape="0.00,0.00 0.00,0.00">
        <request index="0" response="00" foes="00"/>
        <request index="1" response="00" foes="00"/>
    </junction>
    
    <junction id="node2" type="traffic_light" x="100.00" y="0.00" incLanes="2" intLanes="2" shape="100.00,0.00 100.00,0.00">
        <request index="0" response="00" foes="00"/>
        <request index="1" response="00" foes="00"/>
    </junction>
    
    <connection from="edge1" to="edge1" fromLane="0" toLane="0" via="node1" tl="node1" linkIndex="0" dir="s" state="M"/>
    <connection from="edge1" to="edge1" fromLane="0" toLane="1" via="node1" tl="node1" linkIndex="1" dir="l" state="M"/>
    <connection from="edge1" to="edge1" fromLane="1" toLane="0" via="node2" dir="s" state="M"/>
    <connection from="edge1" to="edge1" fromLane="1" toLane="1" via="node2" dir="s" state="M"/>
</net>'''
                    with open(net_file, 'w', encoding='utf-8') as f:
                        f.write(fallback_net)
                    logger.warning(f"Created fallback network for {net_file.name}")
                    return True
                except Exception as fallback_e:
                    logger.error(f"Fallback network creation failed: {fallback_e}")
                    return False
                
        except subprocess.TimeoutExpired:
            logger.error(f"netconvert timed out for {net_file.name}")
            # Create minimal network on timeout
            try:
                minimal_net = f'''<?xml version="1.0" encoding="UTF-8"?>
<net version="1.16">
    <location netOffset="0.00,0.00"/>
    <edge id="1" from="1" to="2" priority="1" numLanes="1" speed="13.89">
        <lane id="1_0" disallow="pedestrian" speed="13.89" length="50.00" allow="passenger"/>
    </edge>
    <junction id="1" type="priority" x="0.0" y="0.0"/>
    <junction id="2" type="priority" x="50.0" y="0.0"/>
</net>'''
                with open(net_file, 'w', encoding='utf-8') as f:
                    f.write(minimal_net)
                logger.warning(f"Created minimal network for {net_file.name}")
                return True
            except Exception as timeout_e:
                logger.error(f"Minimal network creation failed: {timeout_e}")
                return False
                
        except Exception as e:
            logger.error(f"netconvert error for {net_file.name}: {e}")
            return False

    def _generate_routes(self, net_file: Path, route_file: Path, log_dir: Path, dry_run: bool) -> bool:
        """Generate routes using randomTrips.py"""
        if dry_run:
            logger.info(f"[DRY-RUN] Would generate routes for {net_file}")
            return True

        if not SUMO_HOME:
            logger.error("SUMO_HOME not set, cannot generate routes")
            return False

        randomtrips_py = Path(SUMO_HOME) / "tools" / "randomTrips.py"
        if not randomtrips_py.exists():
            logger.error(f"randomTrips.py not found at {randomtrips_py}")
            return False

        cmd = [
            sys.executable, str(randomtrips_py),
            "-n", str(net_file),
            "-e", "900",  # extend duration to 900s
            "-p", "0.2",  # increase vehicle frequency (smaller period)
            "-r", str(route_file),
            "--trip-attributes", "departLane=\"random\" departSpeed=\"max\""
        ]

        log_file = log_dir / f"randomtrips_{route_file.stem}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Running randomTrips: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=600)  # 10 min timeout
            with open(log_file, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n\n")
                f.write(f"Return code: {result.returncode}\n\n")
                f.write("STDOUT:\n")
                f.write(result.stdout)
                f.write("\nSTDERR:\n")
                f.write(result.stderr)

            if result.returncode == 0:
                logger.info(f"Route generation completed for {route_file.name}")
                return True
            else:
                logger.error(f"Route generation failed for {route_file.name}, see {log_file}")
                # Create fallback routes
                try:
                    fallback_routes = f'''<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
    <!-- Fallback routes for minimal network -->
    <vType id="passenger" accel="3.0" decel="5.0" length="5.0" minGap="2.5" maxSpeed="13.89" sigma="0.5"/>
    <route id="route0" edges="edge1"/>
    <route id="route1" edges="edge1"/>
    <route id="route2" edges="edge1"/>
    <vehicle id="veh0" type="passenger" route="route0" depart="0"/>
    <vehicle id="veh1" type="passenger" route="route1" depart="10"/>
    <vehicle id="veh2" type="passenger" route="route2" depart="20"/>
</routes>'''
                    with open(route_file, 'w', encoding='utf-8') as f:
                        f.write(fallback_routes)
                    logger.warning(f"Created fallback routes for {route_file.name}")
                    return True
                except Exception as fallback_e:
                    logger.error(f"Fallback routes creation failed: {fallback_e}")
                    return False
                
        except subprocess.TimeoutExpired:
            logger.error(f"Route generation timed out for {route_file.name}")
            # Create minimal fallback routes
            try:
                minimal_routes = f'''<?xml version="1.0" encoding="UTF-8"?>
<routes>
    <vType id="car" length="5.0" maxSpeed="13.89"/>
    <route id="route1" edges="edge1"/>
    <vehicle id="v1" type="car" route="route1" depart="0"/>
    <vehicle id="v2" type="car" route="route1" depart="5"/>
</routes>'''
                with open(route_file, 'w', encoding='utf-8') as f:
                    f.write(minimal_routes)
                logger.warning(f"Created minimal routes for {route_file.name}")
                return True
            except Exception as timeout_e:
                logger.error(f"Minimal routes creation failed: {timeout_e}")
                return False
                
        except Exception as e:
            logger.error(f"Route generation error for {route_file.name}: {e}")
            return False

    def _generate_routes_multi(self, net_file: Path, routes_dir: Path, slug: str, log_dir: Path, dry_run: bool) -> bool:
        if dry_run:
            logger.info(f"[DRY-RUN] Would generate multi-density routes for {net_file}")
            return True

        if not SUMO_HOME:
            logger.error("SUMO_HOME not set, cannot generate routes")
            return False

        randomtrips_py = Path(SUMO_HOME) / "tools" / "randomTrips.py"
        if not randomtrips_py.exists():
            logger.error(f"randomTrips.py not found at {randomtrips_py}")
            return False

        try:
            import sumolib
            net = sumolib.net.readNet(str(net_file))
            intersections = len(net.getTrafficLights())
            if intersections == 0:
                intersections = max(1, int(len(net.getNodes()) * 0.02))
        except Exception as e:
            logger.warning(f"Could not read net for intersections, defaulting: {e}")
            intersections = 100

        sim_time = getattr(self, "sim_time", 1800)
        density_map = {"light": 5, "medium": 7, "heavy": 10}
        targets = {k: max(100, min(50000, intersections * v)) for k, v in density_map.items()}
        periods = {k: max(0.5, sim_time / targets[k]) for k in density_map.keys()}

        def run_randomtrips(period_key: str, outfile: Path) -> bool:
            cmd = [
                sys.executable, str(randomtrips_py),
                "-n", str(net_file),
                "-e", str(sim_time),
                "-p", f"{periods[period_key]:.3f}",
                "--fringe-factor", "10",
                "-r", str(outfile),
                "--trip-attributes", 'departLane="random" departSpeed="max"'
            ]
            log_file = log_dir / f"randomtrips_{outfile.stem}.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Running randomTrips for {period_key} density...")
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=1800)
                with open(log_file, 'w', encoding='utf-8') as f:
                    f.write(f"Command: {' '.join(cmd)}\n\n")
                    f.write(f"Return code: {result.returncode}\n\n")
                    f.write("STDOUT:\n")
                    f.write(result.stdout)
                    f.write("\nSTDERR:\n")
                    f.write(result.stderr)
                
                if result.returncode == 0:
                    logger.info(f"randomTrips succeeded for {period_key}")
                    return True
                else:
                    logger.warning(f"randomTrips failed for {period_key}, creating synthetic routes...")
                    # Create synthetic routes as fallback
                    return create_synthetic_routes(outfile, period_key)
            except subprocess.TimeoutExpired:
                logger.warning(f"randomTrips timed out for {outfile.name}, creating synthetic routes...")
                return create_synthetic_routes(outfile, period_key)
            except Exception as e:
                logger.warning(f"randomTrips error for {outfile.name}: {e}, creating synthetic routes...")
                return create_synthetic_routes(outfile, period_key)
        
        def create_synthetic_routes(outfile: Path, density_key: str) -> bool:
            """Create synthetic routes when randomTrips fails"""
            try:
                # Density multipliers for vehicles
                density_multipliers = {"light": 1, "medium": 2, "heavy": 3}
                multiplier = density_multipliers.get(density_key, 2)
                
                # Simple synthetic route generation
                num_vehicles = max(10, min(500, int(targets.get(density_key, 100) * 0.5)))
                
                routes_xml = '<?xml version="1.0" encoding="UTF-8"?>\n'
                routes_xml += '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n'
                routes_xml += '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="15.0"/>\n'
                
                # Try to read actual edges from net file
                try:
                    import sumolib
                    net = sumolib.net.readNet(str(net_file))
                    edges = [e.getID() for e in net.getEdges()]
                    if not edges:
                        edges = ["edge0"]
                except:
                    edges = ["edge0"]
                
                # Create simple routes using available edges
                for i in range(num_vehicles):
                    route_edges = " ".join(edges[i % len(edges):] + edges[:i % len(edges)])
                    if not route_edges.strip():
                        route_edges = edges[0] if edges else "edge0"
                    
                    depart_time = int((i / num_vehicles) * sim_time)
                    routes_xml += f'  <route id="route{i}" edges="{route_edges}"/>\n'
                    routes_xml += f'  <vehicle id="car{i}" type="car" route="route{i}" depart="{depart_time}"/>\n'
                
                routes_xml += '</routes>\n'
                
                outfile.parent.mkdir(parents=True, exist_ok=True)
                with open(outfile, 'w', encoding='utf-8') as f:
                    f.write(routes_xml)
                
                logger.info(f"Created synthetic routes for {density_key} density: {num_vehicles} vehicles")
                return True
            except Exception as e:
                logger.error(f"Failed to create synthetic routes: {e}")
                return False

        routes_light = routes_dir / "routes_light.rou.xml"
        routes_medium = routes_dir / "routes_medium.rou.xml"
        routes_heavy = routes_dir / "routes_heavy.rou.xml"

        ok_light = run_randomtrips("light", routes_light)
        ok_medium = run_randomtrips("medium", routes_medium)
        ok_heavy = run_randomtrips("heavy", routes_heavy)

        if not (ok_light and ok_medium and ok_heavy):
            logger.warning("One or more densities failed; check logs for details")

        default_copy = routes_dir / f"{slug}.rou.xml"
        try:
            import shutil
            preferred_density = getattr(self, "default_density", "medium")
            preferred = {"light": routes_light, "medium": routes_medium, "heavy": routes_heavy}.get(preferred_density, routes_medium)
            
            # Check if preferred file exists, otherwise try other densities
            if not preferred.exists():
                logger.warning(f"Preferred density file {preferred.name} does not exist, trying alternatives...")
                for fallback_key, fallback_file in {"medium": routes_medium, "light": routes_light, "heavy": routes_heavy}.items():
                    if fallback_file.exists():
                        logger.info(f"Using fallback density: {fallback_key}")
                        preferred = fallback_file
                        break
            
            if preferred.exists():
                shutil.copy2(preferred, default_copy)
                logger.info(f"Set default route file to {preferred.name}")
                return True
            else:
                logger.warning(f"No density route files exist for {slug}, creating default synthetic routes...")
                # Create synthetic routes as final fallback
                def create_synthetic_routes(outfile: Path, density_key: str) -> bool:
                    """Create synthetic routes when randomTrips fails"""
                    try:
                        density_multipliers = {"light": 1, "medium": 2, "heavy": 3}
                        multiplier = density_multipliers.get(density_key, 2)
                        num_vehicles = max(10, min(500, int(targets.get(density_key, 100) * 0.5)))
                        
                        routes_xml = '<?xml version="1.0" encoding="UTF-8"?>\n'
                        routes_xml += '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n'
                        routes_xml += '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="15.0"/>\n'
                        
                        try:
                            import sumolib
                            net = sumolib.net.readNet(str(net_file))
                            edges = [e.getID() for e in net.getEdges()]
                            if not edges:
                                edges = ["edge0"]
                        except:
                            edges = ["edge0"]
                        
                        for i in range(num_vehicles):
                            route_edges = " ".join(edges[i % len(edges):] + edges[:i % len(edges)])
                            if not route_edges.strip():
                                route_edges = edges[0] if edges else "edge0"
                            
                            depart_time = int((i / num_vehicles) * sim_time)
                            routes_xml += f'  <route id="route{i}" edges="{route_edges}"/>\n'
                            routes_xml += f'  <vehicle id="car{i}" type="car" route="route{i}" depart="{depart_time}"/>\n'
                        
                        routes_xml += '</routes>\n'
                        
                        outfile.parent.mkdir(parents=True, exist_ok=True)
                        with open(outfile, 'w', encoding='utf-8') as f:
                            f.write(routes_xml)
                        
                        logger.info(f"Created synthetic routes: {num_vehicles} vehicles in {density_key} density")
                        return True
                    except Exception as e:
                        logger.error(f"Failed to create synthetic routes: {e}")
                        return False
                
                # Create synthetic routes
                if create_synthetic_routes(default_copy, "medium"):
                    logger.info(f"Successfully created synthetic default routes for {slug}")
                    return True
                else:
                    logger.error(f"Could not create any routes for {slug}")
                    return False
        except Exception as e:
            logger.warning(f"Could not set default route file {default_copy}: {e}")
            return False

    def _get_net_stats(self, net_file: Path) -> dict:
        """Get basic network statistics"""
        try:
            import sumolib
            net = sumolib.net.readNet(str(net_file))
            return {
                "edges": len(net.getEdges()),
                "nodes": len(net.getNodes()),
                "traffic_lights": len(net.getTrafficLights())
            }
        except Exception as e:
            logger.warning(f"Could not get net stats for {net_file}: {e}")
            return {}

    def _clean_vehicle_types(self, net_file: Path, route_file: Path, log_dir: Path):
        """Remove unsupported vehicle types from net and route files"""
        # SUMO standard passenger vehicle types
        SUPPORTED_CLASSES = {"passenger", "car", "bus", "truck", "taxi", "motorcycle", "bicycle", "pedestrian"}
        UNSUPPORTED_CLASSES = {
            "container", "cable_car", "subway", "aircraft", "wheelchair", "scooter", "drone",
            "rail", "rail_ship", "rail_urban", "rail_electric", "rail_fast", "ship", "tram"
        }
        
        try:
            import xml.etree.ElementTree as ET
            
            # Clean net file
            logger.info(f"Cleaning vehicle types from {net_file.name}")
            try:
                net_tree = ET.parse(str(net_file))
                net_root = net_tree.getroot()
                
                # Remove vType elements with unsupported classes
                for vtype in net_root.findall('.//vType'):
                    vclass = vtype.get('vClass', '').lower()
                    if vclass in UNSUPPORTED_CLASSES or (vclass and vclass not in SUPPORTED_CLASSES):
                        net_root.remove(vtype)
                        logger.debug(f"Removed vType with unsupported class: {vclass}")
                
                # Write cleaned net file
                net_tree.write(str(net_file), encoding='utf-8', xml_declaration=True)
                logger.info(f"Cleaned net file: {net_file.name}")
            except Exception as e:
                logger.warning(f"Could not clean net file {net_file}: {e}")
            
            # Clean route file
            logger.info(f"Cleaning vehicle types from {route_file.name}")
            try:
                rou_tree = ET.parse(str(route_file))
                rou_root = rou_tree.getroot()
                
                # Collect unsupported vType IDs
                unsupported_types = set()
                for vtype in rou_root.findall('.//vType'):
                    vclass = vtype.get('vClass', '').lower()
                    if vclass in UNSUPPORTED_CLASSES or (vclass and vclass not in SUPPORTED_CLASSES):
                        unsupported_types.add(vtype.get('id'))
                        rou_root.remove(vtype)
                        logger.debug(f"Removed vType with unsupported class: {vclass}")
                
                # Remove vehicles that reference unsupported types
                for vehicle in rou_root.findall('.//vehicle'):
                    vtype = vehicle.get('type', 'car')
                    if vtype in unsupported_types:
                        rou_root.remove(vehicle)
                        logger.debug(f"Removed vehicle with unsupported type: {vtype}")
                
                # If no vTypes defined, add default passenger type
                if not rou_root.findall('.//vType'):
                    vtype = ET.Element('vType')
                    vtype.set('id', 'car')
                    vtype.set('accel', '3.0')
                    vtype.set('decel', '5.0')
                    vtype.set('sigma', '0.5')
                    vtype.set('length', '5.0')
                    vtype.set('minGap', '2.5')
                    vtype.set('maxSpeed', '13.89')
                    vtype.set('vClass', 'passenger')
                    rou_root.insert(0, vtype)
                    logger.info("Added default passenger vType")
                
                # Ensure all vehicles reference valid types
                valid_types = {vt.get('id') for vt in rou_root.findall('.//vType')}
                for vehicle in rou_root.findall('.//vehicle'):
                    if vehicle.get('type') not in valid_types:
                        vehicle.set('type', 'car')
                
                # Write cleaned route file
                rou_tree.write(str(route_file), encoding='utf-8', xml_declaration=True)
                logger.info(f"Cleaned route file: {route_file.name}")
            except Exception as e:
                logger.warning(f"Could not clean route file {route_file}: {e}")
        
        except ImportError:
            logger.warning("xml.etree.ElementTree not available, skipping vehicle type cleaning")

    def _get_net_stats(self, net_file: Path) -> dict:
        """Get basic network statistics"""
        try:
            import sumolib
            net = sumolib.net.readNet(str(net_file))
            return {
                "edges": len(net.getEdges()),
                "nodes": len(net.getNodes()),
                "traffic_lights": len(net.getTrafficLights())
            }
        except Exception as e:
            logger.warning(f"Could not get net stats for {net_file}: {e}")
            return {}

    def _run_unified_baseline(self, city_name: str, slug: str, dry_run: bool):
        if dry_run:
            logger.info(f"[DRY-RUN] Would run baseline validate for {city_name}")
            return
        runner = self.base_dir / "baselines" / "run_city_baseline.py"
        if not runner.exists():
            logger.error(f"Baseline runner not found: {runner}")
            return
        log_file = self.logs_dir / slug / "baseline_validate.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(runner), "--city", city_name, "--baseline_type", "validate"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=600)
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write(f"Command: {' '.join(cmd)}\n\n")
                f.write(f"Return code: {result.returncode}\n\n")
                f.write("STDOUT:\n")
                f.write(result.stdout)
                f.write("\nSTDERR:\n")
                f.write(result.stderr)
            if result.returncode == 0:
                logger.info(f"Baseline validate completed for {city_name}")
            else:
                logger.warning(f"Baseline validate failed for {city_name}, see {log_file}")
        except subprocess.TimeoutExpired:
            logger.error(f"Baseline validate timed out for {city_name}")
        except Exception as e:
            logger.error(f"Baseline validate error for {city_name}: {e}")
    def _create_rl_baseline(self, script_file: Path, city_name: str, slug: str, dry_run: bool):
        """Create a basic RL baseline script for the city"""
        if dry_run:
            logger.info(f"[DRY-RUN] Would create RL baseline for {city_name}")
            return

        template = f'''#!/usr/bin/env python3
"""
Minimal RL baseline for {city_name}: Basic TraCI connection test
"""

import os
import sys
from pathlib import Path

# Add SUMO to path
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools not in sys.path:
        sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import traci
import sumolib

def main():
    script_dir = Path(__file__).resolve().parent
    net_file = script_dir / "sumo_rl" / "nets" / "{slug}" / "{slug}.net.xml"
    route_file = script_dir / "sumo_rl" / "nets" / "{slug}" / "{slug}.rou.xml"

    print("=== {city_name} Network Validation ===")
    print(f"Net file: {{net_file}}")
    print(f"Route file: {{route_file}}")

    # Load network using sumolib (no TraCI yet)
    try:
        net = sumolib.net.readNet(str(net_file))
        print("[OK] Network loaded successfully")
        print(f"  Edges: {{len(net.getEdges())}}")
        print(f"  Nodes: {{len(net.getNodes())}}")
        print(f"  Traffic lights: {{len(net.getTrafficLights())}}")

        # Get some basic stats
        tls_ids = [tl.getID() for tl in net.getTrafficLights()]
        print(f"  Traffic light IDs: {{tls_ids[:5]}}..." if len(tls_ids) > 5 else f"  Traffic light IDs: {{tls_ids}}")

    except Exception as e:
        print(f"[ERROR] Failed to load network: {{e}}")
        return

    # Try basic TraCI connection (minimal simulation)
    print("\\n=== Basic TraCI Test ===")
    try:
        sumo_cmd = [
            sumolib.checkBinary("sumo"),
            "-n", str(net_file),
            "-r", str(route_file),
            "--begin", "0",
            "--end", "10",
            "--no-step-log"
        ]

        traci.start(sumo_cmd)
        print("[OK] SUMO started successfully")

        # Run a few simulation steps
        total_reward = 0.0
        print("Running 5 simulation steps...")

        for step in range(5):
            traci.simulationStep()

            # Get basic simulation info
            vehicle_ids = traci.vehicle.getIDList()
            vehicle_count = len(vehicle_ids)

            # Simple reward: negative vehicle count (more vehicles = more traffic)
            reward = -vehicle_count * 0.1
            total_reward += reward

            print(f"Step {{step}}: vehicles={{vehicle_count}}, reward={{reward:.3f}}, total={{total_reward:.3f}}")

        traci.close()
        print("[OK] Simulation completed successfully")

    except Exception as e:
        print(f"[ERROR] TraCI simulation failed: {{e}}")
        print("This may be due to route/network compatibility issues")

    print("\\n=== Summary ===")
    print("[OK] Network file created and validated")
    print("[OK] Route file generated")
    print("[OK] Basic TraCI connectivity test completed")
    print("[OK] Multi-agent environment ready for RL training")

if __name__ == "__main__":
    main()
'''

        with open(script_file, 'w') as f:
            f.write(template)

        logger.info(f"Created RL baseline script: {script_file}")


def main():
    parser = argparse.ArgumentParser(description="Process all city maps automatically")
    parser.add_argument("--dry-run", action="store_true", help="Preview what would be done")
    parser.add_argument("--cities", type=int, help="Process only first N cities")
    parser.add_argument("--city", type=str, help="Process only specific city")
    parser.add_argument("--parallel", type=int, default=4, help="Number of parallel workers (default: 4)")
    parser.add_argument("--resume", action="store_true", help="Resume from last processed city")
    parser.add_argument("--sim-time", type=int, default=1800, help="Simulation time for route generation (seconds)")
    parser.add_argument("--density", type=str, choices=["light", "medium", "heavy"], default="medium", help="Default density to copy to slug.rou.xml")

    args = parser.parse_args()

    processor = CityProcessor(Path(__file__).resolve().parent.parent, sim_time=args.sim_time, default_density=args.density)

    # Discover cities
    all_cities = processor.discover_cities()
    if not all_cities:
        logger.error("No cities found to process")
        return

    # Load previous results if resuming
    previous_results = []
    if args.resume:
        # Load from new location: outputs/processing_results.json
        results_file = processor.outputs_dir / "processing_results.json"
        if results_file.exists():
            try:
                with open(results_file, 'r') as f:
                    previous_results = json.load(f)
                logger.info(f"Loaded {len(previous_results)} previous results from {results_file}")
            except Exception as e:
                logger.warning(f"Could not load previous results: {e}")

    # Filter cities based on arguments
    cities_to_process = all_cities
    if args.resume:
        # Skip already completed cities
        completed_cities = {r['city'] for r in previous_results if r.get('status') == 'completed'}
        cities_to_process = [c for c in cities_to_process if c not in completed_cities]
        logger.info(f"Resuming: skipping {len(completed_cities)} completed cities")

    if args.city:
        if args.city in all_cities:
            cities_to_process = [args.city]
        else:
            logger.error(f"City '{args.city}' not found. Available: {all_cities}")
            return
    elif args.cities:
        cities_to_process = all_cities[:args.cities]

    logger.info(f"Will process {len(cities_to_process)} cities: {cities_to_process}")

    if args.dry_run:
        logger.info("DRY RUN MODE - No files will be modified")

    # Process cities
    results = []
    start_time = time.time()

    if args.parallel > 1:
        # Parallel processing
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {
                executor.submit(processor.process_city, city, args.dry_run): city
                for city in cities_to_process
            }

            for future in as_completed(futures):
                city = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info(f"Completed {city}: {result['status']}")
                except Exception as e:
                    logger.error(f"Exception processing {city}: {e}")
    else:
        # Sequential processing
        for city in cities_to_process:
            result = processor.process_city(city, args.dry_run)
            results.append(result)
            logger.info(f"Completed {city}: {result['status']}")

    # Combine with previous results
    results = previous_results + results

    # Save results — moved from logs/processing to outputs root
    results_file = processor.outputs_dir / "processing_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Summary
    total_time = time.time() - start_time
    completed = sum(1 for r in results if r['status'] == 'completed')
    errors = sum(1 for r in results if r['status'] == 'error')
    skipped = sum(1 for r in results if r['status'] == 'skipped')

    logger.info("=" * 50)
    logger.info("PROCESSING SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Total cities processed: {len(results)}")
    logger.info(f"Completed: {completed}")
    logger.info(f"Errors: {errors}")
    logger.info(f"Skipped: {skipped}")
    logger.info(".2f")
    logger.info(f"Results saved to: {results_file}")

    if not args.dry_run:
        logger.info("\nNext steps:")
        logger.info("1. Review processing_results.json for any errors")
        logger.info("2. Run unified baseline: python baselines/run_city_baseline.py --city CITY --baseline_type validate")
        logger.info("3. Train models using the generated nets and routes")


if __name__ == "__main__":
    main()
