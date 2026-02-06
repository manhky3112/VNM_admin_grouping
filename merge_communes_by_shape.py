import os
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
import itertools
import time

# =====================================================
# SETTINGS
# =====================================================
shapefile_path = r"Shape file/Census2019_All_of_Vietnam.shp"

DISTRICT_COL = "district_l"
URBAN_COL = "urban_divi"
ID_COL = "OBJECTID"

# combinations setting
target_group_sizes = [2, 3, 4, 5] 
urban_restrict_opts = [True, False]
district_restrict_opts = [True, False]

# =====================================================
# NEIGHBOR DETECTION
# =====================================================
def get_neighbors(gdf):
    sindex = gdf.sindex
    neighbors = {i: set() for i in gdf.index}

    for i, geom in gdf.geometry.items():
        for j in sindex.intersection(geom.bounds):
            j = gdf.index[j]
            if i != j and geom.touches(gdf.loc[j].geometry):
                neighbors[i].add(j)

    return neighbors


# =====================================================
# INITIAL GROUPING
# =====================================================
def initial_grouping(group, neighbors, target_size, urban_restrict):
    used = set()
    clusters = []


    for idx in group.index:
        if idx in used:
            continue

        cluster = [idx]
        used.add(idx)

        while len(cluster) < target_size:
            last = cluster[-1]
            geom = group.loc[last].geometry
            urban = group.loc[last, URBAN_COL]

            candidates = [
                n for n in neighbors[last]
                if n not in used
            ]

            if not candidates:
                break

            best = None
            max_shared = 0

            if urban_restrict:
                # Priority: same urban_divi
                for n in candidates:
                    if group.loc[n, URBAN_COL] != urban:
                        continue
                    shared = geom.boundary.intersection(
                        group.loc[n].geometry.boundary
                    ).length
                    if shared > max_shared:
                        max_shared = shared
                        best = n

                # Fallback: any urban_divi
                if best is None:
                    for n in candidates:
                        shared = geom.boundary.intersection(
                            group.loc[n].geometry.boundary
                        ).length
                        if shared > max_shared:
                            max_shared = shared
                            best = n
            else:
                # Ignore urban_divi restriction
                for n in candidates:
                    shared = geom.boundary.intersection(
                        group.loc[n].geometry.boundary
                    ).length
                    if shared > max_shared:
                        max_shared = shared
                        best = n

            if best is None or max_shared == 0:
                break

            cluster.append(best)
            used.add(best)

        clusters.append(cluster)

    return clusters


# =====================================================
# SINGLETON MERGE (OPTIMIZED)
# =====================================================
def attach_singletons(group, clusters, urban_restrict):
    cluster_list = clusters.copy()
    geom_cache = {}

    iteration = 0
    while True:
        singletons = [c for c in cluster_list if len(c) == 1]
        if not singletons:
            break

        iteration += 1
        print(f"  Singleton iteration {iteration}: {len(singletons)} singletons, {len(cluster_list)} total clusters")
        merged_any = False

        for s in singletons:
            s_idx = s[0]
            s_geom = group.loc[s_idx].geometry
            s_urban = group.loc[s_idx, URBAN_COL]
            s_bounds = s_geom.bounds

            same_urban = []
            diff_urban = []

            for c in cluster_list:
                if c is s:
                    continue

                # Cache unary_union to avoid repeated computation
                c_key = tuple(c)
                if c_key not in geom_cache:
                    geom_cache[c_key] = unary_union(group.loc[c].geometry)
                c_geom = geom_cache[c_key]
                
                # Skip if bounding boxes don't overlap (quick pre-check)
                c_bounds = c_geom.bounds
                if (s_bounds[2] < c_bounds[0] or s_bounds[0] > c_bounds[2] or
                    s_bounds[3] < c_bounds[1] or s_bounds[1] > c_bounds[3]):
                    continue

                shared = s_geom.boundary.intersection(
                    c_geom.boundary
                ).length
                dist = s_geom.centroid.distance(c_geom.centroid)

                rec = {"cluster": c, "shared": shared, "dist": dist}

                if group.loc[c[0], URBAN_COL] == s_urban:
                    same_urban.append(rec)
                else:
                    diff_urban.append(rec)

            if urban_restrict:
                # Priority 1 & 2: shared boundary
                boundary_same = [r for r in same_urban if r["shared"] > 0]
                if boundary_same:
                    target = max(boundary_same, key=lambda r: r["shared"])["cluster"]
                else:
                    boundary_any = [r for r in diff_urban if r["shared"] > 0]
                    if boundary_any:
                        target = max(boundary_any, key=lambda r: r["shared"])["cluster"]
                    else:
                        # Priority 3 (distance only, urban ignored)
                        all_candidates = same_urban + diff_urban
                        if not all_candidates:
                            continue
                        target = min(all_candidates, key=lambda r: r["dist"])["cluster"]
            else:
                # Ignore urban_divi restriction
                all_candidates = same_urban + diff_urban
                if not all_candidates:
                    continue
                # Prefer shared boundary, otherwise min distance
                boundary_any = [r for r in all_candidates if r["shared"] > 0]
                if boundary_any:
                    target = max(boundary_any, key=lambda r: r["shared"])["cluster"]
                else:
                    target = min(all_candidates, key=lambda r: r["dist"])["cluster"]

            target.append(s_idx)
            cluster_list.remove(s)
            # Invalidate cache entry for modified cluster
            c_key = tuple(target)
            if c_key in geom_cache:
                del geom_cache[c_key]
            merged_any = True
            break

        if not merged_any:
            break

    return cluster_list


# =====================================================
# BUILD MERGED OUTPUT
# =====================================================
def build_merged_rows(group, clusters, district):
    rows = []

    exclude_cols = {'OBJECTID', 'TYPE_3', 'comuune_le', 'commuune__1'}
    keep_first_cols = {'urban_divi', 'provinci_1', 'district_1'}

    keep_cols = [
        c for c in group.columns
        if c not in exclude_cols and c != 'geometry'
    ]

    num_cols = group[keep_cols].select_dtypes(include='number').columns.tolist()
    num_cols = [c for c in num_cols if c not in keep_first_cols]

    non_num_cols = [
        c for c in keep_cols if c not in num_cols and c not in keep_first_cols
    ]

    for cluster in clusters:
        geom = unary_union(group.loc[cluster].geometry)

        row = {
            'district': district,
            'merged_ids': group.loc[cluster, ID_COL].tolist(),
            'geometry': geom
        }

        for col in num_cols:
            row[col] = group.loc[cluster, col].sum()

        for col in keep_first_cols.union(non_num_cols):
            if col in group.columns:
                row[col] = group.loc[cluster[0], col]

        if 'Shape_Leng' in group.columns:
            row['Shape_Leng'] = geom.length
        if 'Shape_Area' in group.columns:
            row['Shape_Area'] = geom.area

        rows.append(row)

    return rows


# =====================================================
# MAIN
# =====================================================

def main():
    gdf = gpd.read_file(shapefile_path)
    gdf = gdf[gdf.is_valid]

    special = gdf[gdf[DISTRICT_COL].isna()].copy()
    normal = gdf[~gdf[DISTRICT_COL].isna()].copy()

    for tgs, urban_restrict, district_restrict in itertools.product(target_group_sizes, urban_restrict_opts, district_restrict_opts):
        fname = f"merged_outputs/merged_communes_gs{tgs}_urban{int(urban_restrict)}_district{int(district_restrict)}.shp"
        if os.path.exists(fname):
            print(f"⏩ {fname} already exists, skipping...")
            continue
        print(f"\n=== Running: group_size={tgs}, urban_restrict={urban_restrict}, district_restrict={district_restrict} ===")
        merged_rows = []
        start_time = time.time()
        if district_restrict:
            # Group by district
            for district, group in normal.groupby(DISTRICT_COL):
                print(f"Processing district: {district}")
                neighbors = get_neighbors(group)
                clusters = initial_grouping(group, neighbors, tgs, urban_restrict)
                clusters = attach_singletons(group, clusters, urban_restrict)
                merged_rows.extend(build_merged_rows(group, clusters, district))
        else:
            group = normal.copy()
            print("Processing all communes as one group (no district restriction)")
            print(f"Total features: {len(group)}")
            neighbors = get_neighbors(group)
            print("Neighbor detection done.")
            clusters = initial_grouping(group, neighbors, tgs, urban_restrict)
            print("Initial grouping done.")
            clusters = attach_singletons(group, clusters, urban_restrict)
            print("Singleton attachment done.")
            merged_rows.extend(build_merged_rows(group, clusters, 'ALL'))

        merged = gpd.GeoDataFrame(
            merged_rows, geometry='geometry', crs=gdf.crs
        )

        final = pd.concat([merged, special], ignore_index=True)
        final = gpd.GeoDataFrame(final, geometry='geometry', crs=gdf.crs)

        # Output filename
        fname = f"merged_outputs/merged_communes_gs{tgs}_urban{int(urban_restrict)}_district{int(district_restrict)}.shp"
        final.to_file(fname)
        print(f"✅ {fname} saved successfully")
        print(f"⏱️ Elapsed time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
