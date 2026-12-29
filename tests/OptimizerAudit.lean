import Lean
import Reshard.Optimizer

#print axioms Reshard.Optimizer.local_cell
#print axioms Reshard.Optimizer.by_name
#print axioms Reshard.Optimizer.next_step
#print axioms Reshard.Optimizer.next_local
#print axioms Reshard.Optimizer.next_assembled
#print axioms Reshard.Optimizer.next_sharded

open Lean in
run_cmd do
  let header := (← getEnv).header
  let mut count : Nat := 0
  for name in header.moduleNames, data in header.moduleData do
    if name == `Reshard.Optimizer then
      for info in data.constants do
        if info.isAxiom then throwError "unproved declaration {info.name}"
        if info.isTheorem then
          count := count + 1
          for dep in ← collectAxioms info.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains dep do
              throwError "unexpected axiom {dep} in {info.name}"
  if count == 0 then throwError "no optimizer theorems"
  logInfo m!"Audited {count} optimizer theorems including generated helpers"
