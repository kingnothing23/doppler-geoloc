@echo off
rem ADS-B (OpenSky) for the AeroSonicDB sessions used in the ground-truth test.
rem Box: 30 km around Adelaide airport (YPAD), which contains the 3 recording places.
rem Clip times in the dataset are local Adelaide time, converted here to UTC:
rem   until 2023-04-02 -> UTC = local - 10h30 ; after -> UTC = local - 9h30.
rem Windows = first to last aircraft clip of the session, +-10 min.
rem Strictly sequential, one hourly partition at a time (OpenSky efficient-use rules).
rem Order: short sessions first (pilot to check OpenSky coverage in Adelaide).
cd /d "%~dp0\.."
if not exist adsb mkdir adsb
python fetch_adsb.py --start 2023-03-01T02:49Z --end 2023-03-01T03:55Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc1_s05.csv.gz
python fetch_adsb.py --start 2023-04-24T01:47Z --end 2023-04-24T02:51Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc2_s18.csv.gz
python fetch_adsb.py --start 2023-05-09T02:45Z --end 2023-05-09T03:41Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc2_s24.csv.gz
python fetch_adsb.py --start 2023-04-14T22:08Z --end 2023-04-15T02:48Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc0_s12.csv.gz
python fetch_adsb.py --start 2023-04-06T04:27Z --end 2023-04-06T09:53Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc0_s10.csv.gz
python fetch_adsb.py --start 2022-12-12T02:58Z --end 2022-12-12T11:04Z --center -34.945 138.531 --radius-km 30 --out adsb\asdb_loc0_s02.csv.gz
echo Done. Files in adsb\
pause
