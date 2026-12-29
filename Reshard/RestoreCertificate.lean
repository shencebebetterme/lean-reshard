import Reshard.Certificate
import Reshard.Restore

/-! Replay one tensor of a checked Hub restore in the Lean kernel. The source
contains the actual shard bytes, so export a certificate only for shareable data. -/
namespace Reshard.HF

open Lean Reshard.Dense Reshard.Wire Reshard.Wire.Literal

private def textLit (s : String) :=
  let codes := listLit (s.toList.map fun c => toString c.toNat)
  s!"(String.ofList ({codes}.map Char.ofNat))"

private def routesLit (xs : Routes) :=
  listLit (xs.map fun (name, file) => s!"({textLit name}, {textLit file})")

private def sampleLit {n : Nat} (s : Sample n) :=
  s!"⟨{s.process}, shardName, dataType, {chunkLit s.dest}, " ++
    s!"{listLit (s.items.map itemLit)}, #{listLit (s.bits.toList.map toString)}⟩"

/-- Emit only after full validation. Recheck the selected typed observations and
their shared source name before abbreviating repeated fields in the certificate. -/
def restoreCertificate (traceRaw indexRaw : String) (files : List (String × ByteArray))
    (name : String) : Except String String := do
  let manifest ← parseManifest indexRaw
  let weights ← inventory files
  let routes := locations weights
  unless matchIndex manifest.routes routes do throw "shard index mismatch"
  let some ⟨n, src⟩ := weights.find? (fun w => w.2.name == name)
    | throw "the tensor is absent from this checkpoint"
  let trace ← parse traceRaw
  let world ← trace.getObjValAs? Nat "world_size"
  let ranks := (← (← trace.getObjVal? "ranks").getArr?).toList
  let mode ← placement n (← (← trace.getObjVal? "placements").getObjValAs? String name)
  let samples ← ranks.mapIdxM (sample src)
  if n > 4 || world > 8 || src.bytes.size > 4096 || routes.length > 16 ||
      routes.any (fun p => p.1.length > 128) ||
      (samples.map (fun s => s.bits.size)).sum > 128 then
    throw "restore certificate exceeds the small-trace budget"
  unless verify src mode world samples do throw "unverified observations"
  unless samples.all (fun s => s.items.all (fun i =>
      i.storage_index.fqn == name && i.dest_index.fqn == name)) do
    throw "expected one tensor name"
  let modeLit := match mode with
    | .replicate => ".replicate"
    | .shard i => s!".shard ⟨{i.val}, by decide⟩"
  let data := listLit (src.bytes.toList.map toString)
  return String.intercalate "\n" [
    "import Reshard",
    "",
    "open Reshard Reshard.Dense",
    "namespace RestoreEvidence",
    "set_option maxHeartbeats 8000000",
    "set_option maxRecDepth 16384",
    "",
    s!"def tensorName := {textLit name}",
    s!"def shardName := {textLit src.file}",
    s!"def dataType := {textLit src.dtype}",
    s!"def raw := ByteArray.mk #{data}",
    s!"def src : Source {n} := ⟨tensorName, {pointLit src.shape}, shardName, dataType, " ++
      s!"{src.width}, {src.start}, {src.stop}, raw⟩",
    s!"def mode : Placement {n} := {modeLit}",
    s!"def samples : List (Sample {n}) := {listLit (samples.map sampleLit)}",
    s!"def declared : Routes := {routesLit manifest.routes}",
    s!"def physical : Routes := {routesLit routes}",
    "",
    "theorem agreement : matchIndex declared physical = true := by decide +kernel",
    "theorem present : (src.name, src.file) ∈ physical := by decide +kernel",
    s!"theorem accepted : verify src mode {world} samples = true := by decide +kernel",
    "",
    s!"theorem route (s : Sample {n}) (hs : s ∈ samples) :",
    "    (src.name, s.file) ∈ declared ∧ (∀ f, (src.name, f) ∈ declared → f = s.file) :=",
    "  verified_file agreement present accepted hs",
    "",
    s!"theorem restoredByte (s : Sample {n}) (hs : s ∈ samples) (q : Point {n})",
    "    (hq : Inside s.dest.sizes q) (j : Fin src.width) :",
    "    let p := add s.dest.key.offset q",
    "    ∃ word, s.bits[RowMajor.number s.dest.sizes q]? = some word ∧",
    "      ∃ _ : src.addr p + j.val < src.bytes.size,",
    "        word / 256 ^ j.val % 256 = src.bytes[src.addr p + j.val].toNat :=",
    "  verify_byte accepted hs hq j",
    "",
    "#print axioms route",
    "#print axioms restoredByte",
    "end RestoreEvidence", ""]

end Reshard.HF
