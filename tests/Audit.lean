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
      `Reshard.Certificate, `Reshard, `Main] do
    unless seen.contains required do throwError "missing module {required}"
  if count == 0 then throwError "no imported theorems"
  logInfo m!"Audited {seen.size} modules, {count} theorem declarations including generated helpers"
