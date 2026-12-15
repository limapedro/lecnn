# `.lecnn` model format — version 5

Little-endian binary layout written by `lecnn_model_save` / read by `lecnn_model_load`.

```
Header
  char[4]  magic "LECN"
  u32      version = 5 (v5 adds `kernel_h`/`kernel_w` to lecnn_node — pool kernel,
           resize output size, or conv dilation depending on op; node = 76 bytes;
           older files are rejected)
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
  u8[]     weight payload (payload_bytes; FP32, or nibble-packed INT4)
  u32      num_scales, then num_scales x f32 per-output-channel scales (INT4)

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
