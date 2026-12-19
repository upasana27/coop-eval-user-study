# State-sensitive CI: explicit mapping and unresolved scope choice

Reference: Definitions 1--5 and Algorithms 1--2 in
https://arxiv.org/html/2502.06976v3 . The formal definitions are evaluated
relative to a domain-specific mapping F, which the abstract definitions do not
uniquely prescribe. This file describes the mapping actually tested.

## Confirmed owner instructions

The loop rule compares the same object ID and its contents/cooking state;
it ignores holder and position. A cooked/plated soup returned after a partial
pot is changed state, not automatically a loop. An unchanged onion returned
to its giver is a loop even if the agents moved while carrying it.

The owner also confirmed that Definition 1 uses the associated object's effects
and preconditions, as in the onion-handoff example. This is the primary result;
whole-operator matching is retained only as a sensitivity diagnostic.

## Grounding and predicates

Native old-dynamics ZSC-Eval transitions are pinned and replayed against every
stored physical state and reward. Only successful interactions are mapped to
effect-producing operators. Identities persist through pickups, placements,
pot filling, plating and delivery; ingredients and dish IDs remain linked to
their soup. The source engine’s actual interaction order is used to ground
each operator, but the analysis only admits a strictly later joint timestep
for the receiver, matching Algorithm 2's saved effect lists.

Object predicates encode type, counter/pot location or holder, and (for soup)
contained ingredient/dish IDs, onion count and cooking timer. Agent predicates
encode position, orientation and empty hand. The grounded preconditions use
the acting agent’s required state and the observed held/target object facts.
The mapped add and delete sets are the actual differences between the
interaction's symbolic before/after states, not full snapshots mislabeled as
add effects. Native readiness and capacity checks additionally gate success.
Movement and passive cooking create no intentional inter-agent source action;
they can invalidate previously stored effect predicates.

This grounded-object precondition mapping is explicit; the formal definitions
alone do not establish it as the only possible mapping F. Per-operator add-set
and precondition records are retained for review.

## Definition 1

Require a nonempty add set, a different agent, and a strictly later joint
timestep. Test the complete chosen add set as a subset of the receiver's chosen
preconditions. Count distinct giver-action/receiver-action pairs, not matching
predicates independently. Keep all qualifying pairs, rather than selecting
one latest object writer. Discard an effect when any of its add facts becomes
false; later reintroduction has a new source. The indexed implementation is
checked against a separate exhaustive action-pair enumeration.

Two effect scopes are preserved, with the primary choice now owner-confirmed:

- Object projection (primary): compare the associated object's add facts with
  its receiver preconditions, as illustrated by the onion-on-counter example.
- Literal full action: include the operator's entire add set, including the
  giver's empty-hand effect. With this mapping it yields zero CI; it is not
  silently substituted for the object interpretation or omitted.

The exclusion of empty effects prevents vacuous subset matches from crediting
failed interactions. No action-success flag from the drifting legacy mapper
is trusted over the validated physical transition.

## Definitions 2--3

Track each object and its ingredient/dish descendants through the episode.
Successful delivery records symbolic goal facts for the soup and its contents,
matching the paper's onion-to-served-soup example and delivered-object array.
An object remaining on a counter or in an unfinished pot has no delivery goal
fact. A final-step pot insertion therefore does not earn constructive credit
merely because the action succeeds. The full replay and a version excluding
the unobserved final post-state are reported separately.

## Definition 4

Store immutable (time, intrinsic-state) possession records per object/agent.
For giver loops, compare a future acquisition with the object's state at the
giver's enabling action. For receiver loops, compare prior possession with
the state received/used by the receiver. Intrinsic state contains object type,
ingredient/dish identities, onion count and cooking timer, excluding location
and holder. Acquisition at the receiver time itself does not constitute prior
possession. State-sensitive native traces and hand-constructed cases verify
changed-state returns and unchanged-state cycles separately.

## Definition 5 and reporting

Constructive means both goal-reaching and non-looping. Otherwise classify as
looping when a loop exists, or non-goal-reaching when no delivery goal exists.
Nonconstructive total is looping plus non-goal-reaching, consistent with the
owner's previously stated reporting convention.

This implements the tests relative to the documented symbolic mapping and the
owner-confirmed effect scope and state comparison. The abstract definitions do
not uniquely prescribe every predicate in F; this implementation makes that
domain grounding reviewable. It is not a claim that the publication's numerical
tables or original aggregation procedure have been recovered exactly.
