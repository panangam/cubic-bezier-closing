# Arc-Line and Arc-Arc Intersection Math

This note describes a vectorizable way to intersect circular arcs produced by dilating a polyline.

The implementation should start from the original polyline representation:

```python
points: (N, 2) array
closed: bool
```

The directed edges are

```python
if closed:
    directed_edges = np.roll(points, -1, axis=0) - points
else:
    directed_edges = points[1:] - points[:-1]
```

For an interior vertex `i`, define

```python
e_prev = points[i]   - points[i - 1]
e_next = points[i+1] - points[i]
```

with the obvious wrapped indexing for a closed polyline.

The signed turn at the vertex is

```python
turn = cross2d(e_prev, e_next)
```

where

```python
cross2d(a, b) = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
```

The existing code uses

```python
turn > 0
```

to classify a vertex as one that should produce a valid arc.

No angles, `atan2`, or normalized vectors are needed anywhere in the arc-membership test.

---

## 1. Arc representation derived from directed edges

An arc at vertex

\[
c = p_i
\]

has known radius \(r\).

Its angular bounds should be derived directly from the two incident directed edges.

Define the 90-degree CCW rotation

\[
R(x,y)=(-y,x).
\]

Then a pair of radial boundary directions can be constructed as

\[
s = R(e_{\mathrm{prev}}), \qquad
e = R(e_{\mathrm{next}}).
\]

If the dilation boundary being constructed lies on the opposite side of the polyline, negate both:

\[
s = -R(e_{\mathrm{prev}}), \qquad
e = -R(e_{\mathrm{next}}).
\]

Negating both does not affect any of the cross-product sign tests below.

The vectors `s` and `e` do **not** need to be unit length. Their lengths are irrelevant; only their directions matter.

Likewise, for a candidate point \(x\), the vector

\[
v = x-c
\]

does not need to be normalized.

### Why rotating the directed edges works

The incident directed edges are tangents to the offset circle at the endpoints of the round join. Rotating an edge by 90 degrees gives the corresponding radial direction.

Rotating both incident edges by the same 90-degree rotation preserves their signed turning orientation:

\[
\operatorname{cross}(R(a),R(b))
=
\operatorname{cross}(a,b).
\]

Therefore

```python
cross2d(s, e)
```

has the same sign as

```python
cross2d(e_prev, e_next)
```

when `s` and `e` are both rotated in the same way.

---

## 2. Arc-membership predicate without angles

Assume the arc is the **CCW sweep from `s` to `e`**.

For a candidate vector

\[
v=x-c,
\]

compute

\[
A = \operatorname{cross}(s,v),
\]

\[
B = \operatorname{cross}(v,e),
\]

and

\[
K = \operatorname{cross}(s,e).
\]

Here `cross(a,b)` is the scalar 2D cross product.

### Arc sweep of at most 180 degrees

If

\[
K \ge 0,
\]

the CCW sweep from `s` to `e` is at most 180 degrees.

Then `v` lies inside the angular interval iff

\[
A \ge 0
\quad\text{and}\quad
B \ge 0.
\]

In NumPy form:

```python
inside = (cross2d(s, v) >= -eps) & (cross2d(v, e) >= -eps)
```

### Arc sweep greater than 180 degrees

If

\[
K < 0,
\]

the CCW sweep from `s` to `e` is greater than 180 degrees.

Then `v` lies inside the angular interval iff

\[
A \ge 0
\quad\text{or}\quad
B \ge 0.
\]

In NumPy form:

```python
inside = (cross2d(s, v) >= -eps) | (cross2d(v, e) >= -eps)
```

A vectorized predicate is therefore:

```python
def point_direction_on_ccw_arc(v, s, e, eps=0.0):
    a = cross2d(s, v)
    b = cross2d(v, e)
    k = cross2d(s, e)

    minor_or_semicircle = k >= 0

    return np.where(
        minor_or_semicircle,
        (a >= -eps) & (b >= -eps),
        (a >= -eps) | (b >= -eps),
    )
```

For the current use case, where valid arcs are generated only when

```python
cross2d(e_prev, e_next) > 0
```

and both boundary directions are obtained using the same 90-degree rotation, the valid arc is normally the first case:

```python
cross2d(s, e) > 0
```

so the test simplifies to

```python
inside = (
    (cross2d(s, v) >= -eps)
    & (cross2d(v, e) >= -eps)
)
```

if it is guaranteed that every generated arc has a positive turn smaller than or equal to pi.

If the implementation may later support reflex/major arcs, retain the general predicate.

---

## 3. Arc-line / arc-segment intersection

Treat the arc first as its supporting circle, generate ordinary line-circle intersection candidates, then apply:

1. the segment parameter bounds;
2. the arc angular-membership predicate.

Let a segment be

\[
p(t)=p_0+t\,d,
\qquad
d=p_1-p_0,
\qquad
0\le t\le1.
\]

Let the arc have center \(c\) and radius \(r\).

### Closest point on the infinite line

Compute

\[
L^2=d\cdot d.
\]

Then

\[
t_c =
\frac{(c-p_0)\cdot d}{L^2}.
\]

The closest point on the infinite line is

\[
q=p_0+t_c d.
\]

The squared distance from the circle center to the line is

\[
d_\perp^2 = \|q-c\|^2.
\]

Define

\[
h^2 = r^2-d_\perp^2.
\]

Then:

- \(h^2<0\): no line-circle intersection;
- \(h^2=0\): tangent;
- \(h^2>0\): two line-circle intersections.

For numerical code, accept

```python
h2 >= -eps
```

and clamp before the square root:

```python
h2_clamped = np.maximum(h2, 0.0)
```

### Recover the two segment parameters

The offset in line parameter is

\[
\Delta t
=
\sqrt{\frac{h^2}{L^2}}.
\]

Therefore

\[
t_- = t_c-\Delta t,
\qquad
t_+ = t_c+\Delta t.
\]

For each candidate `t`:

```python
on_segment = (t >= -eps) & (t <= 1 + eps)
x = p0 + t[..., None] * d
v = x - c
on_arc = point_direction_on_ccw_arc(v, s, e, eps)
valid = on_segment & on_arc
```

Each segment-arc pair can produce zero, one, or two valid intersection points.

### Degenerate segment

If

```python
dot(d, d) == 0
```

the segment is a point. Handle this separately or mask it out before dividing.

---

## 4. Arc-arc intersection

Again, first intersect the two supporting circles, then test each candidate against both arc angular intervals.

For circles

\[
(c_1,r_1), \qquad (c_2,r_2),
\]

define

\[
\delta = c_2-c_1,
\]

and

\[
D^2 = \delta\cdot\delta,
\qquad
D=\sqrt{D^2}.
\]

### Circle-circle rejection tests

There is no intersection if

\[
D > r_1+r_2
\]

or

\[
D < |r_1-r_2|.
\]

In squared form, useful for rejecting before taking a square root:

\[
D^2 > (r_1+r_2)^2
\]

or

\[
D^2 < (r_1-r_2)^2.
\]

If the circles survive these tests, compute

\[
D=\sqrt{D^2}.
\]

### Intersection chord

Define the unit direction from the first center to the second:

\[
u=\frac{\delta}{D}.
\]

The signed distance from \(c_1\) to the midpoint of the common chord is

\[
a=
\frac{r_1^2-r_2^2+D^2}{2D}.
\]

The squared half-chord length is

\[
h^2=r_1^2-a^2.
\]

Clamp small negative numerical values:

```python
h = np.sqrt(np.maximum(h2, 0.0))
```

The chord midpoint is

\[
m=c_1+a\,u.
\]

Define the perpendicular unit vector

\[
u^\perp=(-u_y,u_x).
\]

The two circle-circle candidates are

\[
x_- = m-hu^\perp,
\]

\[
x_+ = m+hu^\perp.
\]

For each candidate `x`:

```python
v1 = x - c1
v2 = x - c2

on_arc1 = point_direction_on_ccw_arc(v1, s1, e1, eps)
on_arc2 = point_direction_on_ccw_arc(v2, s2, e2, eps)

valid = on_arc1 & on_arc2
```

Each arc-arc pair can produce zero, one, or two intersection points.

---

## 5. Coincident-circle case

If

\[
c_1=c_2
\]

and

\[
r_1=r_2,
\]

the two supporting circles coincide and the standard circle-circle formula divides by \(D=0\).

This is not a discrete intersection problem: two arcs may overlap over a finite interval.

Handle this as a separate case.

Depending on what the caller needs, reasonable policies include:

- report the case as `overlapping`;
- only report shared arc endpoints;
- reject it if the geometry construction guarantees it cannot occur.

Do not feed coincident circles into the ordinary two-point circle-circle formula.

---

## 6. Recommended implementation decomposition

Keep the geometric carrier intersection separate from the domain restrictions.

### Segment-segment

Already implemented.

Domain restriction:

```python
0 <= t <= 1
0 <= u <= 1
```

### Segment-arc

1. intersect segment's supporting line with arc's supporting circle;
2. obtain up to two candidate points;
3. keep candidate only if its line parameter is in `[0, 1]`;
4. keep candidate only if `x - center` lies inside the arc's radial wedge.

### Arc-arc

1. intersect the two supporting circles;
2. obtain up to two candidate points;
3. keep candidate only if it lies in arc 1's radial wedge;
4. keep candidate only if it lies in arc 2's radial wedge.

This makes the arc-specific logic one reusable predicate.

---

## 7. Suggested polyline-to-arc preprocessing

A useful preprocessing function can construct all arc metadata directly from `points` and `closed`.

Conceptually, each valid arc needs:

```python
center       # original vertex
radius
start_dir    # rotated incoming directed edge
end_dir      # rotated outgoing directed edge
```

For a closed polyline:

```python
directed_edges = np.roll(points, -1, axis=0) - points

e_prev = np.roll(directed_edges, 1, axis=0)
e_next = directed_edges

turn = cross2d(e_prev, e_next)
valid = turn > 0

start_dir = rot90(e_prev)
end_dir   = rot90(e_next)
centers   = points
```

where

```python
def rot90(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)
```

For an open polyline:

```python
directed_edges = points[1:] - points[:-1]

e_prev = directed_edges[:-1]
e_next = directed_edges[1:]

turn = cross2d(e_prev, e_next)
valid_inner = turn > 0

centers   = points[1:-1]
start_dir = rot90(e_prev)
end_dir   = rot90(e_next)
```

If it is convenient for indexing elsewhere, these can instead be stored in arrays of length `len(points)` with invalid entries at the endpoints.

If the actual dilation boundary requires the opposite radial side, use

```python
start_dir = -rot90(e_prev)
end_dir   = -rot90(e_next)
```

for both directions.

The same sign must be applied to both boundary vectors.

---

## 8. Numerical tolerances

Use tolerances rather than exact floating-point comparisons.

There are two different kinds of tests:

### Distance-like tests

Examples:

```python
h2 >= 0
D <= r1 + r2
```

These have length or squared-length units. Their epsilon should therefore be scaled to the geometry.

### Cross-product angular tests

For non-unit vectors,

\[
\operatorname{cross}(s,v)
\]

scales with both vector lengths.

Therefore a fixed absolute epsilon is not scale invariant.

A robust sign test can instead use something proportional to

\[
\|s\|\,\|v\|.
\]

For example:

```python
cross2d(s, v) >= -angle_eps * norm(s) * norm(v)
```

where `angle_eps` is dimensionless and small.

If the input scale is controlled and exact boundary classification is not sensitive, a simpler fixed epsilon may be sufficient.

Normalizing `s`, `e`, and `v` is still unnecessary for the actual algorithm.

---

## 9. Important assumptions

The simple arc construction above assumes:

1. the arc center is the original polyline vertex;
2. its endpoints are determined by the two incident edge normals;
3. the arc sweep direction is known from the construction;
4. valid arcs correspond to the same directed-turn convention currently used by

```python
cross2d(e_prev, e_next) > 0
```

5. zero-length polyline edges have already been removed or handled.

The key invariant is:

> Start from the directed incoming and outgoing polyline edges. Rotate both by the same 90-degree operation (and optionally negate both) to obtain radial arc-boundary directions. Then perform all angular interval tests using only cross-product signs.

No explicit angle representation is needed.
