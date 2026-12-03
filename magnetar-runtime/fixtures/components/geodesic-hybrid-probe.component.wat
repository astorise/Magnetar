;; Exercise the nested 1.18.0 configuration through the Component ABI.
;; `run` returns one only when all values match the Wasmtime test.
(component
  (import "magnetar:model-component-graph/model-config@1.18.0" (instance $cfg
    (type $mixer (enum "mamba3" "differential-tpa"))
    (export "geodesic-hybrid-mixer" (type $mixer-e (eq $mixer)))
    (type $mamba (record
      (field "heads" u32) (field "head-dimension" u64)
      (field "groups" u32) (field "rank" u32)
      (field "state-dimension" u64) (field "angles" u64)
      (field "epsilon" float64) (field "decay-floor" float64)
      (field "zero-centered-norm" bool)))
    (export "mamba3-mixer-config" (type $mamba-e (eq $mamba)))
    (type $attention (record
      (field "query-heads" u32) (field "signal-heads" u32)
      (field "kv-heads" u32) (field "head-dimension" u64)
      (field "rank" u32) (field "epsilon" float64)
      (field "zero-centered-norm" bool) (field "score-scale" float64)
      (field "softcap" float64) (field "window-left" u64)
      (field "round-bfloat16" bool)))
    (export "differential-tpa-config" (type $attention-e (eq $attention)))
    (type $activation (enum "silu" "sigmoid"))
    (export "gate-activation" (type $activation-e (eq $activation)))
    (type $gate (record (field "activation" $activation-e) (field "offset" float64)))
    (export "differential-output-gate" (type $gate-e (eq $gate)))
    (type $hybrid (record
      (field "layers" (list $mixer-e))
      (field "mamba3" $mamba-e)
      (field "attention" $attention-e)
      (field "attention-gate" (option $gate-e))
      (field "routed-input-size" u64)
      (field "embedding-l2-epsilon" float64)
      (field "max-positions" u64)))
    (export "geodesic-hybrid-config" (type $hybrid-e (eq $hybrid)))
    (export "geodesic-hybrid" (func (result (option $hybrid-e))))))
  (core module $memory
    (memory (export "memory") 1)
    (global $next (mut i32) (i32.const 1024))
    (func (export "realloc") (param i32 i32 i32 i32) (result i32)
      (local $ptr i32)
      global.get $next local.get 2 i32.add i32.const 1 i32.sub
      i32.const 0 local.get 2 i32.sub i32.and local.tee $ptr
      local.get 3 i32.add global.set $next local.get $ptr))
  (core instance $mem (instantiate $memory))
  (alias core export $mem "memory" (core memory $linear))
  (alias core export $mem "realloc" (core func $realloc))
  (core func $hybrid (canon lower (func $cfg "geodesic-hybrid")
    (memory $linear) (realloc $realloc)))
  (core module $probe
    (import "" "memory" (memory 1))
    (import "" "hybrid" (func $hybrid (param i32)))
    ;; Outer option at 0; layers at 8; Mamba-3 at 16; attention at 80;
    ;; gate option at 160; routed size, epsilon and limit at 184/192/200.
    (func (export "run") (result i32)
      (local $ptr i32)
      i32.const 0 call $hybrid
      i32.const 0 i32.load8_u i32.eqz
      if i32.const 0 return end
      i32.const 8 i32.load local.set $ptr
      i32.const 12 i32.load i32.const 2 i32.eq
      if (result i32)
        local.get $ptr i32.load8_u i32.const 0 i32.eq
        local.get $ptr i32.const 1 i32.add i32.load8_u i32.const 1 i32.eq i32.and
        i32.const 16 i32.load i32.const 4 i32.eq i32.and
        i32.const 24 i64.load i64.const 4 i64.eq i32.and
        i32.const 32 i32.load i32.const 1 i32.eq i32.and
        i32.const 36 i32.load i32.const 2 i32.eq i32.and
        i32.const 40 i64.load i64.const 8 i64.eq i32.and
        i32.const 48 i64.load i64.const 2 i64.eq i32.and
        i32.const 56 f64.load f64.const 0.125 f64.eq i32.and
        i32.const 64 f64.load f64.const 0.25 f64.eq i32.and
        i32.const 72 i32.load8_u i32.const 1 i32.eq i32.and
        i32.const 80 i32.load i32.const 4 i32.eq i32.and
        i32.const 84 i32.load i32.const 3 i32.eq i32.and
        i32.const 88 i32.load i32.const 1 i32.eq i32.and
        i32.const 96 i64.load i64.const 2 i64.eq i32.and
        i32.const 104 i32.load i32.const 2 i32.eq i32.and
        i32.const 112 f64.load f64.const 0.125 f64.eq i32.and
        i32.const 120 i32.load8_u i32.const 0 i32.eq i32.and
        i32.const 128 f64.load f64.const 0.5 f64.eq i32.and
        i32.const 136 f64.load f64.const 0 f64.eq i32.and
        i32.const 144 i64.load i64.const 0 i64.eq i32.and
        i32.const 152 i32.load8_u i32.const 1 i32.eq i32.and
        i32.const 160 i32.load8_u i32.const 1 i32.eq i32.and
        i32.const 168 i32.load8_u i32.const 1 i32.eq i32.and
        i32.const 176 f64.load f64.const -0.5 f64.eq i32.and
        i32.const 184 i64.load i64.const 4 i64.eq i32.and
        i32.const 192 f64.load f64.const 0.125 f64.eq i32.and
        i32.const 200 i64.load i64.const 128 i64.eq i32.and
      else
        i32.const 0
      end))
  (core instance $i (instantiate $probe
    (with "" (instance (export "memory" (memory $linear)) (export "hybrid" (func $hybrid))))))
  (func (export "run") (result u32) (canon lift (core func $i "run")))
)
