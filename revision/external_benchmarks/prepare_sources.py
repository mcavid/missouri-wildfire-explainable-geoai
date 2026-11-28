"""Download official source products and save compact Missouri extracts."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import json

import geopandas as gpd
import pandas as pd
import requests

OUT = Path(__file__).resolve().parent / 'sources'
WRC = 'https://wildfirerisk.org/wp-content/uploads/2026/04/wrc_download_20260415.xlsx'
CENSUS = 'https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip'
SERVICE = 'https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_MTBS_01/MapServer'
LAYERS = {2021:77, 2022:79, 2023:80, 2024:82, 2025:84}

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def extract_wrc(path):
    with ZipFile(path) as z:
        strings = [''.join(t.text or '' for t in r.findall('.//{*}t'))
                   for r in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(z.read('xl/worksheets/sheet4.xml'))
    records = []
    for row in sheet.findall('.//{*}row'):
        values = {}
        for cell in row.findall('{*}c'):
            value = cell.findtext('{*}v')
            if value is not None:
                col = cell.get('r').rstrip('0123456789')
                values[col] = strings[int(value)] if cell.get('t') == 's' else value
        if row.get('r') == '1':
            assert [values[c] for c in ['A','C','D','M']] == ['GEOID','STUSPS','NAME','BP_STATE_RANK']
        if values.get('C') == 'MO':
            records.append([values['A'],values['D'],float(values['M'])])
    assert len(records) == 115
    pd.DataFrame(records,columns=['GEOID','county','BP_STATE_RANK']).to_csv(OUT/'wrc_missouri.csv',index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workbook',type=Path)
    parser.add_argument('--counties',type=Path)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest={}
    with TemporaryDirectory() as tmp:
        for name,url,given in [('wrc.xlsx',WRC,args.workbook),('counties.zip',CENSUS,args.counties)]:
            path=given or Path(tmp)/name
            if given is None:
                response=requests.get(url,timeout=90)
                response.raise_for_status()
                path.write_bytes(response.content)
            manifest[name]=dict(url=url,sha256=digest(path))
            if name=='wrc.xlsx':
                extract_wrc(path)
            else:
                counties=gpd.read_file(path,where="STATEFP = '29'")[['GEOID','geometry']]
                assert len(counties)==115
                counties.to_crs(5070).to_file(OUT/'mo_counties.gpkg',layer='counties',driver='GPKG')
    for year,layer in LAYERS.items():
        url=f'{SERVICE}/{layer}/query'
        params=dict(where=f"year = {year} AND fire_type = 'Wildfire' AND map_prog = 'MTBS'",
                    geometry='-95.8,35.9,-89,40.7',inSR=4326,geometryType='esriGeometryEnvelope',
                    spatialRel='esriSpatialRelIntersects')
        count=requests.get(url,params={**params,'returnCountOnly':'true','f':'json'},timeout=45).json()['count']
        r=requests.get(url,params={**params,'f':'geojson','outSR':4326,'returnGeometry':'true',
                      'outFields':'fire_id,fire_name,year,fire_type,irwinid,map_id,map_prog'},timeout=60)
        r.raise_for_status()
        data=r.json()
        assert len(data['features'])==count and not data.get('exceededTransferLimit')
        path=OUT/f'mtbs_{year}.geojson'
        path.write_bytes(r.content)
        manifest[path.name]=dict(url=r.url,count=count,sha256=digest(path))
    (OUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    main()
