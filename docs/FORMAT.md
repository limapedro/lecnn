# `.lecnn` model format — version 2

Little-endian binary layout written by `lecnn_model_save` / read by `lecnn_model_load`.

```
Header
  char[4]  magic "LECN"
  u32      version = 2 (v2 adds `beta` to lecnn_node; v1 files are rejected)
  u32      slot_count
  u32      node_count
  u32      input_slot
  u32      output_slot

Slots (slot_count entries)
  u32      dtype (lecnn_dtype)
  u32      dims
  u32      flags (LECNN_TENSOR_WEIGHT = persistent weight with payload)
  i64[4]   shape
  u64      payload_bytes (weight slots only; 0 otherwise)
  u8[]     weight payload (payload_bytes, FP32 in v1)

Nodes (node_count entries)
  lecnn_node serialized verbatim (op, inputs, weight/bias slots, scalars)
```

Notes / limitations of v1:

- Only FP32 weight payloads are written; activation slots carry metadata only
  (their shapes are re-inferred at execution time from the input shape).
- `lecnn_node` serialization is the raw C struct — same-compiler/same-ABI files
  only. A versioned, field-by-field node encoding is planned before any public
  model files are distributed.
- Validation on load: magic and version are checked; truncated files are rejected.
