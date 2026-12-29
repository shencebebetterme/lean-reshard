import Reshard.Routing
import Reshard.Json

/-!
A bounded local adapter for the dense, one-file-per-weight Hugging Face
profile. Read only regular shard files physically present next to the index.
Never turn an untrusted "weight_map" entry into a filesystem path.
-/
namespace Reshard.HF

open Lean Reshard.Dense Reshard.Wire

abbrev Weight := Σ n, Source n

structure Manifest where
  size : Nat
  routes : Routes

def parseManifest (raw : String) : Except String Manifest := do
  let j ← parse raw
  fields j ["metadata", "weight_map"]
  let md ← j.getObjVal? "metadata"
  fields md ["total_size"]
  let payload ← md.getObjValAs? Nat "total_size"
  let map ← (← j.getObjVal? "weight_map").getObj?
  if map.isEmpty || map.size > 512 then throw "expected between 1 and 512 index keys"
  let routes ← map.toList.mapM fun (key, file) => do
    return (key, ← file.getStr?)
  return ⟨payload, routes⟩

private def width : String → Except String Nat
  | "U8" | "I8" => .ok 1
  | "BF16" | "F16" | "I16" => .ok 2
  | "F32" | "I32" => .ok 4
  | "F64" | "I64" => .ok 8
  | other => .error s!"unsupported dtype {other}"

private def descriptor (file : String) (raw : ByteArray) (base : Nat) (key : String)
    (entry : Json) : Except String Weight := do
  if key.isEmpty || key.length > 1024 then throw "invalid tensor name"
  fields entry ["shape", "data_offsets", "dtype"]
  let dims ← entry.getObjValAs? (Array Nat) "shape"
  if dims.size > 64 || dims.contains 0 then throw s!"unsupported shape for {key}"
  let dtype ← entry.getObjValAs? String "dtype"
  let w ← width dtype
  let [a, b] ← entry.getObjValAs? (List Nat) "data_offsets" | throw "expected two offsets"
  let src : Source dims.size := ⟨key, dims.toVector, file, dtype, w, base + a, base + b, raw⟩
  unless src.valid do throw s!"byte length or bounds mismatch for {key}"
  return ⟨dims.size, src⟩

def parseShard (file : String) (raw : ByteArray) : Except String (List Weight) := do
  if raw.size < 10 then throw "short safetensors file"
  let length := wordLE raw 0 8
  let base := 8 + length
  if length > 1024 * 1024 || base > raw.size then throw "invalid safetensors header size"
  let some text := String.fromUTF8? (raw.extract 8 base) | throw "invalid UTF-8 header"
  unless text.startsWith "{" do throw "expected safetensors header object"
  let header ← (← parse text).getObj?
  if header.size > 513 then throw "too many shard entries"
  let mut weights := []
  for (name, entry) in header.toList do
    if name == "__metadata__" then
      -- DCP's custom metadata can describe partial tensors. Never interpret it as a dense export.
      fields entry ["format"]
      unless (← entry.getObjValAs? String "format") == "pt" do throw "expected PyTorch metadata"
    else
      weights := (← descriptor file raw base name entry) :: weights
  if weights.isEmpty then throw "empty shard"
  let spans := weights.map (fun x => (x.2.start, x.2.stop))
  unless packed raw.size base (spans.mergeSort (fun a b => a.1 ≤ b.1)) do
    throw "shard payload has a gap, overlap or trailing bytes"
  return weights

private def shardName (name : String) : Bool :=
  match name.splitOn "-" with
  | ["model", index, "of", tail] =>
    match tail.splitOn "." with
    | [count, "safetensors"] =>
      index.length == 5 && count.length == 5 && index.toList.all Char.isDigit &&
        count.toList.all Char.isDigit
    | _ => false
  | _ => false

def loadShardFiles (index : System.FilePath) : IO (List (String × ByteArray)) := do
  let dir := index.parent.getD "."
  let mut files := []
  let mut total := 0
  for entry in ← dir.readDir do
    if entry.fileName.endsWith ".safetensors" then
      unless shardName entry.fileName do throw (IO.userError "unexpected local shard basename")
      let md ← entry.path.symlinkMetadata
      unless md.type == .file do throw (IO.userError "expected regular shard files")
      total := total + md.byteSize.toNat
      if total > 16 * 1024 * 1024 || files.length >= 128 then
        throw (IO.userError "checkpoint exceeds 16 MiB or 128 files")
      let bytes ← IO.FS.readBinFile entry.path
      if bytes.size != md.byteSize.toNat then throw (IO.userError "file size changed during read")
      files := (entry.fileName, bytes) :: files
  return files.mergeSort (fun a b => a.1 ≤ b.1)

def inventory (files : List (String × ByteArray)) : Except String (List Weight) := do
  let mut all := []
  for (file, bytes) in files do
    all := (← parseShard file bytes) ++ all
    if all.length > 512 then throw "more than 512 physical tensors"
  return all

def locations (weights : List Weight) : Routes :=
  weights.map fun w => (w.2.name, w.2.file)

def payloadSize (weights : List Weight) :=
  (weights.map fun w => w.2.stop - w.2.start).sum

end Reshard.HF
