# 001: Read an OEM file and sample states

## User story

As a user, I want to read an OEM file and sample states at a specific time
interval so that I can obtain position and velocity at the times I need.

## Acceptance criteria

- I can read a valid OEM file.
- I can choose a sampling interval.
- Each sampled state provides its epoch, position, and velocity.
- Sampling starts at each segment's useable start time and includes its useable
  stop time. The final interval may be shorter than requested.
- States at times between the file's stored epochs are interpolated.
- For multi-segment files, sampling is performed within each segment; uniform
  spacing across segment boundaries is not guaranteed.
