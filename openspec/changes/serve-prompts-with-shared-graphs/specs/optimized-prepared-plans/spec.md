## ADDED Requirements

### Requirement: The Graphs Of Shared Lengths Stay Cached

Runtime SHALL keep the graphs a Component built, with their plans, for reuse by later requests of the same length. The graphs of lengths that requests share (prompt buckets, chunks, served passes, passes over several rows) and those of exact prompt lengths SHALL each have their own bound, and a graph SHALL evict only one of its own class, the least recently used. A graph that a request needs and no longer finds SHALL be built once and kept.

#### Scenario: A run of unusual prompts

- **GIVEN** a model whose bucket graphs are cached
- **WHEN** twenty prompts of twenty lengths above the largest bucket are generated one after another
- **THEN** every bucket graph is still cached, and the graphs of the last eight prompts are

#### Scenario: A graph leaves while its request runs

- **GIVEN** a request between two decode steps
- **WHEN** its graph has left the cache
- **THEN** the next step builds it, and the step after finds it
