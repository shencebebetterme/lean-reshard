import Reshard.Shards
import Reshard.Report

/-! Match rank-local DCP observations to a sharded HF Hub checkpoint. -/
namespace Reshard.HF

open Lean Reshard.Dense Reshard.Wire

def placement (n : Nat) (text : String) : Except String (Placement n) := do
  if text == "replicate" then return .replicate
  let ["shard", axis] := text.splitOn ":" | throw "expected replicate or shard:AXIS"
  if axis.length > 2 then throw "invalid shard axis"
  let some i := axis.toNat? | throw "expected a natural shard axis"
  unless toString i == axis do throw "non-canonical shard axis"
  if h : i < n then return .shard ⟨i, h⟩ else throw "shard axis outside shape"

variable {n : Nat}

/-- Decode one tensor of one already parsed rank. The caller checks the rank
key set and order against its placement request, then runs `Dense.verify`. -/
def sample (src : Source n) (process : Nat) (rank : Json) : Except String (Sample n) := do
  let j ← rank.getObjVal? src.name
  fields j ["file", "dtype", "chunks", "items", "bits"]
  let [dest] ← chunks n src.name (← j.getObjVal? "chunks")
    | throw "expected one DTensor chunk per rank"
  let raw ← (← j.getObjVal? "items").getArr?
  if raw.size > 64 then throw "too many reads for one DTensor"
  let items ← raw.toList.mapM (readItem n)
  let bits ← j.getObjValAs? (Array Nat) "bits"
  if bits.size > 65536 then throw "too many words in a local sample"
  return ⟨process, ← j.getObjValAs? String "file", ← j.getObjValAs? String "dtype",
    dest, items, bits⟩

private def diagnose (src : Source n) (mode : Placement n) (world : Nat)
    (samples : List (Sample n)) : Json := Id.run do
  for s in samples do
    let context := [("fqn", toJson src.name), ("rank", toJson s.process)]
    if s.file != src.file then
      return reject "file_mismatch" (context ++
        [("expected", toJson src.file), ("actual", toJson s.file)])
    if s.dtype != src.dtype then
      return reject "dtype_mismatch" (context ++
        [("expected", toJson src.dtype), ("actual", toJson s.dtype)])
    let dest := placed src.name src.shape mode world s.process
    if s.dest != dest then
      return reject "placement_mismatch" (context ++
        [("expected", chunkJson dest), ("actual", chunkJson s.dest)])
    unless s.dest.Fits src.shape do return reject "empty_shard" context
    let expected := plan [whole src.name src.shape] [s.dest]
    unless s.items.Perm expected do
      return reject "read_mismatch" (context ++
        [("expected", toJson (expected.map itemJson)), ("actual", toJson (s.items.map itemJson))])
    if s.bits.size != s.dest.sizes.toList.prod then
      return reject "word_count" (context ++ [("expected", toJson s.dest.sizes.toList.prod),
        ("actual", toJson s.bits.size)])
    for i in [:s.bits.size] do
      let q := RowMajor.position s.dest.sizes i
      let p := add s.dest.key.offset q
      if s.bits[i]? != some (src.word p) then
        return reject "word_mismatch" (context ++ [
          ("point", pointJson p), ("dest_local", pointJson q), ("file", toJson src.file),
          ("file_offset", toJson (src.addr p)), ("width", toJson src.width),
          ("expected", toJson (src.word p)), ("actual", toJson s.bits[i]?)])
  return reject "restore_rejected" [("fqn", toJson src.name)]

/-- Check the complete index and all shard descriptors, then replay exactly
the tensors listed in the independent placement request. -/
def restore (traceRaw indexRaw : String) (files : List (String × ByteArray)) :
    Except String Json := do
  let manifest ← parseManifest indexRaw
  let weights ← inventory files
  let routes := locations weights
  unless matchIndex manifest.routes routes do
    return reject "index_mismatch" [("indexed", toJson manifest.routes), ("physical", toJson routes)]
  unless manifest.size == payloadSize weights do
    return reject "index_size" [("indexed", toJson manifest.size),
      ("physical", toJson (payloadSize weights))]
  let trace ← parse traceRaw
  fields trace ["version", "world_size", "placements", "ranks"]
  unless (← trace.getObjValAs? Nat "version") == 2 do throw "expected restore schema version 2"
  let world ← trace.getObjValAs? Nat "world_size"
  if world == 0 || world > 32 then throw "expected 1 to 32 ranks"
  let ranks := (← (← trace.getObjVal? "ranks").getArr?).toList
  if ranks.length != world then return reject "rank_count" []
  let requests ← (← trace.getObjVal? "placements").getObj?
  if requests.isEmpty || requests.size > 512 then throw "expected 1 to 512 declared placements"
  for r in ranks do
    if !(← r.getObj?).keys.isPerm requests.keys then return reject "request_set" []
  let mut details := #[]
  let mut values := 0
  let mut bytes := 0
  let mut unique := 0
  let mut readCount := 0
  for (key, text) in requests.toList do
    let some ⟨order, src⟩ := weights.find? (fun w => w.2.name == key)
      | return reject "missing_weight" [("fqn", toJson key)]
    let label ← text.getStr?
    let mode ← placement order label
    let evidence ← ranks.mapIdxM (sample src)
    let words := (evidence.map (fun s => s.bits.size)).sum
    values := values + words
    if values > 262144 then throw "restore exceeds 262144 local words"
    unless verify src mode world evidence do return diagnose src mode world evidence
    let readsForKey := (evidence.map (fun s => s.items.length)).sum
    readCount := readCount + readsForKey
    unique := unique + src.shape.toList.prod
    bytes := bytes + words * src.width
    details := details.push (Json.mkObj [("fqn", toJson key), ("dtype", toJson src.dtype),
      ("file", toJson src.file), ("placement", toJson label), ("size", pointJson src.shape),
      ("reads", toJson readsForKey), ("values_checked", toJson words)])
  let skipped := (manifest.routes.map Prod.fst).filter (fun key => !requests.contains key)
  return Json.mkObj [("valid", toJson true), ("indexed_tensors", toJson weights.length),
    ("indexed_bytes", toJson manifest.size), ("tensors", toJson details.size),
    ("ranks", toJson world), ("shards", toJson files.length), ("reads", toJson readCount),
    ("unique_values", toJson unique), ("values_checked", toJson values),
    ("bytes_checked", toJson bytes), ("skipped", toJson skipped), ("weights", .arr details)]

end Reshard.HF
