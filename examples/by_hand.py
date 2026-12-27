"""The OT path and crossing pairs, by hand. Run it with: python examples/by_hand.py

We follow one straight path from noise to data, then look at two pairs that cross
at the origin. Finally we follow the average velocity with 4 Euler steps, for
independent coupling and for a non-crossing coupling.
"""

from poc.experiments.by_hand import by_hand

d = by_hand()
print(f"OT path from x0 = {d['x0']} to x1 = {d['x1']}")
print("   t   x_t                  target velocity")
for r in d["interpolation"]:
    print(f"{r['t']:4.2f}   {r['x_t']!s:20s} {r['target_velocity']}")

print("\nCrossing pairs at t = 0.5:")
for c in d["crossing_pairs_at_half"]:
    print(f"  {c['pair']}: x_t = {c['x_t_at_half']}, velocity = {c['velocity']}")
print(f"  average velocity at (0, 0): {d['average_velocity_at_origin_half']}")

for key in ("euler_independent", "euler_non_crossing"):
    trace = d[key]
    print(f"\n4-step Euler, {trace['coupling']} coupling:")
    for r in trace["rows"]:
        v = "" if r["v"] is None else f"v = {r['v']}"
        print(f"  t = {r['t']:.2f}  x = {r['x']}  {v}")
    print(f"  path length / displacement = {trace['path_length_ratio']:.4f}")
