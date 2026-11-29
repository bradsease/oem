# Comparing Ephemerides

[Back to documentation index](index.md) | [Working with Data](data.md)

OEM objects currently support basic comparison operations if certain conditions are met. To compare two ephemerides, they must have overlapping segments with identical reference frames and central bodies. Position and velocity comparisons are calculated in the segment reference frame and no corrections are applied for rotating reference frames. Reference frame conversions are not currently supported.

Central-body names are compared case-insensitively for state, segment, and
ephemeris subtraction: `EARTH`, `Earth`, and `earth` identify the same center.
The original state and metadata labels are preserved. Different bodies,
barycenters, and site-relative origins remain incompatible; no name aliases
or origin conversions are applied.

TLE and OMM propagation/conversion emit `EARTH`, and body-centered Horizons
output uses uppercase body names. This follows the uppercase naming convention
in the [SANA Orbit Centers registry](https://sanaregistry.org/r/orbit_centers)
referenced by CCSDS 502.0-B-3, Annex B2. Section 7.5.3 requires normative KVN
text values to be entirely uppercase or entirely lowercase; section 4.2.4.6
specifically requires `EARTH` for TLE-based OMMs. Reading and rewriting existing
OEMs and OMMs does not normalize their metadata labels.

To compare ephemerides, subtract two OEM objects. The resulting `StateCompare` object supports the `.segments` method and the `.steps` method of the regular OEM object.

The following example calculates direct position and velocity differences in 60-second intervals.

```python
diff = ephemeris1 - ephemeris2
for diff_state in diff.steps(60):
    print(diff_state.epoch, diff_state.position, diff_state.velocity)
```

Range and geometric range-rate calculations are also supported. Range rate is
the signed radial projection of relative velocity: positive when the states are
moving apart and negative when they are moving together. It is zero for
identical positions, where the radial direction is undefined.

```python
for diff_state in diff.steps(60):
    print(diff_state.epoch, diff_state.range, diff_state.range_rate)
```

Relative position and velocity are also available in the origin state's
radial, in-track, cross-track (RIC) frame:

```python
for diff_state in diff.steps(60):
    print(diff_state.epoch, diff_state.position_ric, diff_state.velocity_ric)
```

`velocity_ric` includes rotation of the RIC frame. When the origin state has
acceleration, this includes changes in the orbital plane caused by normal
acceleration. When origin acceleration is absent, the calculation assumes a
fixed orbital plane. Target acceleration is not required. RIC comparisons
require an inertial input frame.
