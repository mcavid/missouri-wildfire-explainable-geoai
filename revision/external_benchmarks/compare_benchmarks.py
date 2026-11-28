"""Reproduce the two descriptive comparisons from the preserved external extracts."""
import json
from pathlib import Path
import re
import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import union_all

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / 'data'
SOURCE = OUT / 'sources'
HIGH = ['High','Very High']

def county_comparison(grid):
    counties=gpd.read_file(SOURCE/'mo_counties.gpkg')
    wrc=pd.read_csv(SOURCE/'wrc_missouri.csv',dtype={'GEOID':str})
    pieces=grid.overlay(counties,how='intersection',keep_geom_type=True)
    pieces['area_km2']=pieces.area/1e6
    for score in ['rf_susc','rf_nested_oof_prob']:
        pieces[score]=pieces[score]*pieces.area/1e6
    total=pieces.groupby('GEOID')[['area_km2','rf_susc','rf_nested_oof_prob']].sum()
    common_km2=union_all(grid.geometry).intersection(union_all(counties.geometry)).area/1e6
    assert np.isclose(total.area_km2.sum(),common_km2,rtol=1e-9)
    for score in ['rf_susc','rf_nested_oof_prob']:
        total[score]=total[score]/total.area_km2
    table=wrc.merge(total,on='GEOID',validate='one_to_one')
    assert len(table)==115 and table.notna().all().all() and table.area_km2.gt(0).all()
    table.to_csv(OUT/'county_comparison.csv',index=False)
    return {c:table[c].corr(table.BP_STATE_RANK,method='spearman') for c in ['rf_susc','rf_nested_oof_prob']}

def compare_perimeters(grid):
    features=[]
    for path in sorted(SOURCE.glob('mtbs_*.geojson')):
        features.extend(json.loads(path.read_bytes())['features'])
    fires=gpd.GeoDataFrame.from_features(features,crs=4326).to_crs(5070)
    assert fires.fire_type.eq('Wildfire').all() and fires.map_prog.eq('MTBS').all()
    assert fires.fire_id.is_unique and fires.year.between(2021,2025).all()
    fires.geometry=fires.geometry.make_valid()
    pieces=grid.overlay(fires,keep_geom_type=True)
    pieces=pieces.loc[pieces.area>0].copy()
    pieces['km2']=pieces.area/1e6
    areas=pieces.groupby('fire_id').km2.sum()
    affected=fires.loc[fires.fire_id.isin(areas.index),['fire_id','fire_name','year','irwinid']].copy()
    affected['area_in_grid_km2']=affected.fire_id.map(areas)
    with sqlite3.connect(f'file:{DATA}/InFORM_FireOccurrence_MO.gpkg?mode=ro',uri=True) as db:
        fields=db.execute('SELECT RelatedIrwinIDs,FORID,GlobalID FROM Incidents WHERE CalendarYear BETWEEN 2021 AND 2025').fetchall()
    pattern=r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}'
    ids={v for row in fields for field in row if field for v in re.findall(pattern,field.lower())}
    affected['exact_id_in_selected_inventory']=affected.irwinid.fillna('').str.strip('{}').str.lower().isin(ids)
    affected.to_csv(OUT/'mtbs_events.csv',index=False)
    footprint=union_all(pieces.geometry)
    footprint_area=grid.geometry.intersection(footprint).area/1e6
    independent_area=union_all(fires.geometry).intersection(union_all(grid.geometry)).area/1e6
    assert np.isfinite(footprint_area).all() and np.isclose(footprint.area/1e6,independent_area,rtol=1e-9)
    assert np.isclose(footprint.area/1e6,footprint_area.sum())
    by_class=pd.DataFrame(dict(map_class=grid.susceptibility_class,grid_area_km2=grid.area/1e6,
                               mtbs_area_km2=footprint_area)).groupby('map_class').sum()
    by_class=by_class.loc[['Very Low','Low','Moderate',*HIGH]]
    by_class.to_csv(OUT/'mtbs_area_by_map_class.csv')
    return dict(fires=len(affected),matched=int(affected.exact_id_in_selected_inventory.sum()),
                area_km2=footprint.area/1e6,upper_area_fraction=by_class.loc[HIGH].mtbs_area_km2.sum()/footprint_area.sum(),
                upper_grid_fraction=by_class.loc[HIGH].grid_area_km2.sum()/by_class.grid_area_km2.sum())

def main():
    grid=gpd.read_file(DATA/'Missouri_Wildfire_Susceptibility_5km.gpkg')
    nested=pd.read_csv(DATA/'missouri_wildfire_model_encoded.csv',usecols=['grid_id','rf_nested_oof_prob'])
    grid=grid.merge(nested,on='grid_id',validate='one_to_one')
    assert len(grid)==7229 and grid.crs.to_epsg()==5070
    summary=dict(county_spearman=county_comparison(grid),perimeters=compare_perimeters(grid))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
