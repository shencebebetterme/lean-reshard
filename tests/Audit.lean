import Lean
import Reshard
import Main

#print axioms Reshard.intersection_coordinates
#print axioms Reshard.badCell_witness
#print axioms Reshard.layoutOK_iff
#print axioms Reshard.writing_plan
#print axioms Reshard.Valid.exactly_once
#print axioms Reshard.Valid.no_writer_outside
#print axioms Reshard.Valid.read_safe
#print axioms Reshard.checkPlan_reassembles
#print axioms Reshard.via_intermediate
#print axioms Reshard.planRanks_checked
#print axioms Reshard.checkRanks_iff
#print axioms Reshard.checkRanks_local_reassembles
#print axioms Reshard.RowMajor.number_spec
#print axioms Reshard.RowMajor.position_spec

#print axioms Reshard.checkRequests_writer
#print axioms Reshard.checkRequests_single
#print axioms Reshard.checkRequests_replicas
#print axioms Reshard.checkRequests_untouched
#print axioms Reshard.Dense.wordLE_byte
#print axioms Reshard.Dense.verify_cell
#print axioms Reshard.Dense.verify_byte
#print axioms Reshard.Dense.verify_process
#print axioms Reshard.Dense.verify_shards
#print axioms Reshard.Dense.verify_replicas
#print axioms Reshard.Dense.verified_file
#print axioms Reshard.Dense.packed_cover

#print axioms Reshard.Continuation.Update.necessary
#print axioms Reshard.Continuation.Update.check_iff
#print axioms Reshard.Continuation.Update.impossible
#print axioms Reshard.Continuation.update_at
#print axioms Reshard.Continuation.rate_present
#print axioms Reshard.Continuation.update_coverage
#print axioms Reshard.Continuation.consistent_updates
#print axioms Reshard.Continuation.coverage
#print axioms Reshard.Continuation.preserve
#print axioms Reshard.Continuation.step_assemble
#print axioms Reshard.Continuation.continuation
#print axioms Reshard.Continuation.replay_events
#print axioms Reshard.Continuation.distinguish

open Lean in
run_cmd do
  let header := (← getEnv).header
  let mut seen : Array Name := #[]
  let mut count : Nat := 0
  for name in header.moduleNames, data in header.moduleData do
    if name.getRoot == `Reshard || name == `Main then
      seen := seen.push name
      for info in data.constants do
        if info.isAxiom then throwError "unproved declaration {info.name}"
        if info.isTheorem then
          count := count + 1
          for dep in ← collectAxioms info.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains dep do
              throwError "unexpected axiom {dep} in {info.name}"
  for required in [`Reshard.Geometry, `Reshard.Layout, `Reshard.Plan, `Reshard.Execute,
      `Reshard.Distributed, `Reshard.Json, `Reshard.Report, `Reshard.RowMajor, `Reshard.Replay,
      `Reshard.Certificate, `Reshard.Requests, `Reshard.Dense, `Reshard.Routing, `Reshard.Shards,
      `Reshard.Restore, `Reshard.RestoreCertificate, `Reshard.Optimizer,
      `Reshard.UpdateConsistency, `Reshard.Continuation, `Reshard, `Main] do
    unless seen.contains required do throwError "missing module {required}"
  if count == 0 then throwError "no imported theorems"
  logInfo m!"Audited {seen.size} modules, {count} theorem declarations including generated helpers"
