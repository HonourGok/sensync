"""Filming places, assigned by eye from one frame per video (automatic matching in scene_groups.py was the starting point).
Writes folds.json: 4 folds, no place in two folds, both classes in every fold."""
import collections
import json
import os

A = lambda s: s.split()
SCENES = {  # place: (fold, videos)
    "field_two_groves": (0, A("DRONE_026136 DRONE_027137 DRONE_029139 DRONE_030140 DRONE_032142 DRONE_034144 DRONE_036146 DRONE_037147 DRONE_038148 DRONE_041151 DRONE_045155 DRONE_047157 DRONE_048158 DRONE_049159 DRONE_051161 DRONE_053163")),
    "spruce_edge": (0, A("BIRD_02584 BIRD_02685 BIRD_03190 BIRD_03291 BIRD_03392 BIRD_03493")),
    "bush": (0, A("BIRD_00463")),
    "open_sky": (0, A("BIRD_02483 BIRD_02988 BIRD_03594 BIRD_041100")),
    "birch_line": (1, A("DRONE_054164 DRONE_055165 DRONE_056166 DRONE_057167 DRONE_058168 DRONE_059169 DRONE_060170 DRONE_061171 DRONE_062172 DRONE_063173 DRONE_064174 DRONE_065175 DRONE_066176 DRONE_067177 DRONE_068178 DRONE_070180 DRONE_071181 DRONE_072182 DRONE_073183 DRONE_074184 DRONE_075185 DRONE_076186 DRONE_077187 DRONE_078188 DRONE_079189 DRONE_080190 DRONE_083193 DRONE_085195 DRONE_086196 DRONE_087197 DRONE_088198 DRONE_089199 DRONE_094204 DRONE_095205 DRONE_096206")),
    "harbour": (1, A("BIRD_00665 BIRD_00766 BIRD_01170 BIRD_01271 BIRD_01372 BIRD_01574 BIRD_01473 BIRD_00867 BIRD_00968 BIRD_01069")),
    "green_hill": (2, A("BIRD_00160 BIRD_00261 BIRD_00362 DRONE_001111 DRONE_002112 DRONE_003113 DRONE_004114 DRONE_005115 DRONE_006116 DRONE_007117 DRONE_008118 DRONE_012122 DRONE_013123 DRONE_014124 DRONE_015125 DRONE_016126 DRONE_017127 DRONE_018128 DRONE_019129 DRONE_021131 DRONE_022132 DRONE_023133 DRONE_025135 DRONE_040150")),
    "bare_trees": (2, A("BIRD_01675 BIRD_01776 BIRD_01877 BIRD_01978")),
    "red_bushes": (2, A("BIRD_02079 BIRD_02180 BIRD_02281 BIRD_02382")),
    "dark_forest": (3, A("DRONE_042152 DRONE_043153 DRONE_044154")),
    "cloud_hill": (3, A("DRONE_069179")),
    "meadow": (3, A("BIRD_02786 BIRD_02887 BIRD_03089 BIRD_042101 BIRD_03695 BIRD_03897 BIRD_044103")),
}
if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    V = {v.split("/")[1]: v for v in json.load(open(f"{here}/folds.json"))}
    out = {V[v]: {"scene": s, "fold": f} for s, (f, z) in SCENES.items() for v in z}
    assert set(out) == set(V.values()) and len(out) == sum(len(z) for _, z in SCENES.values()) == 115
    json.dump(out, open(f"{here}/folds.json", "w"), indent=0, sort_keys=True)
    c = collections.Counter((q["fold"], v.split("/")[1].split("_")[0]) for v, q in out.items())
    print(len(SCENES), "places", sorted(c.items()))
