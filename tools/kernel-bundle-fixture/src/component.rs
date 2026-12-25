//! A `kernel-package` Component written at run time, so that bundles compiled
//! on the machine can be embedded without a wasm toolchain.
//!
//! The host allows one core instance, one memory and no import. Everything is
//! static data of that memory in canonical ABI layout; a chunk points into its
//! archive.

use std::fmt::Write;

use magnetar_kernel::kernel_artifact_source::{SourceBundleDescriptor, signed_digest_string};

use crate::KernelBundle;

/// `sha256:` and 64 hex digits.
const DIGEST: usize = 71;
/// The result of `read-chunk`, after the 8 bytes of the one of `list-bundles`.
const CHUNK: usize = 16;
/// Where the host writes the digest it passes.
const SCRATCH: usize = 32;
const SCRATCH_BYTES: usize = 128;
/// A `bundle-descriptor`: two strings, a u64 and an enum.
const RECORD: usize = 32;
const RECORDS: usize = SCRATCH + SCRATCH_BYTES;
const PAGE: usize = 65536;

/// The data segments, filled from `end` on.
struct Data {
    segments: String,
    end: usize,
}

impl Data {
    fn put(&mut self, at: usize, bytes: &[u8]) {
        let _ = write!(self.segments, "(data (i32.const {at}) \"");
        for byte in bytes {
            let _ = write!(self.segments, "\\{byte:02x}");
        }
        self.segments.push_str("\")\n");
    }

    /// Appends `bytes` and returns their address.
    fn push(&mut self, bytes: &[u8]) -> usize {
        let at = self.end;
        self.put(at, bytes);
        self.end += bytes.len();
        at
    }
}

fn words(words: &[usize]) -> Vec<u8> {
    words
        .iter()
        .flat_map(|word| (*word as u32).to_le_bytes())
        .collect()
}

/// A Component that serves the archives of `embedded` and names `resolvable`.
pub fn kernel_package(
    embedded: &[&KernelBundle],
    resolvable: &[SourceBundleDescriptor],
) -> wat::Result<Vec<u8>> {
    let count = embedded.len() + resolvable.len();
    let mut data = Data {
        segments: String::new(),
        end: RECORDS + count * RECORD,
    };
    data.put(0, &words(&[RECORDS, count]));
    let mut reads = String::new();
    let listed = embedded
        .iter()
        .map(|bundle| (bundle.descriptor(), Some(&bundle.archive)))
        .chain(resolvable.iter().map(|named| (named.clone(), None)));
    for (index, (descriptor, archive)) in listed.enumerate() {
        let availability = u8::from(archive.is_none());
        let label = format!("bundle-{index}");
        let label_at = data.push(label.as_bytes());
        let digest = signed_digest_string(&descriptor.manifest_digest);
        let digest_at = data.push(digest.as_bytes());
        let mut record = words(&[label_at, label.len(), digest_at, digest.len()]);
        record.extend(descriptor.declared_size.to_le_bytes());
        record.push(availability);
        data.put(RECORDS + index * RECORD, &record);
        if let Some(archive) = archive {
            let at = data.push(archive);
            let size = archive.len();
            let _ = writeln!(
                reads,
                "(if (call $same (local.get $digest) (i32.const {digest_at}))
                   (then (return (call $chunk (i32.const {at}) (i32.const {size})
                     (local.get $offset) (local.get $max)))))"
            );
        }
    }
    let pages = data.end.div_ceil(PAGE);
    let segments = data.segments;
    wat::parse_str(format!(
        r#"(component
  (core module $main
    (memory (export "memory") {pages})
    {segments}
    (func (export "realloc") (param i32 i32 i32 i32) (result i32)
      (if (i32.gt_u (local.get 3) (i32.const {SCRATCH_BYTES})) (then (unreachable)))
      (i32.const {SCRATCH}))
    (func (export "list-bundles") (result i32)
      (i32.const 0))
    (func $same (param $a i32) (param $b i32) (result i32)
      (local $i i32)
      (loop $next
        (if (i32.ne
              (i32.load8_u (i32.add (local.get $a) (local.get $i)))
              (i32.load8_u (i32.add (local.get $b) (local.get $i))))
          (then (return (i32.const 0))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br_if $next (i32.lt_u (local.get $i) (i32.const {DIGEST}))))
      (i32.const 1))
    (func $chunk (param $at i32) (param $size i32) (param $offset i64) (param $max i32) (result i32)
      (local $start i32) (local $take i32)
      (local.set $start (local.get $size))
      (if (i64.lt_u (local.get $offset) (i64.extend_i32_u (local.get $size)))
        (then (local.set $start (i32.wrap_i64 (local.get $offset)))))
      (local.set $take (i32.sub (local.get $size) (local.get $start)))
      (if (i32.gt_u (local.get $take) (local.get $max))
        (then (local.set $take (local.get $max))))
      (i32.store8 (i32.const {CHUNK}) (i32.const 0))
      (i32.store offset=4 (i32.const {CHUNK}) (i32.add (local.get $at) (local.get $start)))
      (i32.store offset=8 (i32.const {CHUNK}) (local.get $take))
      (i32.const {CHUNK}))
    (func (export "read-chunk")
      (param $digest i32) (param $length i32) (param $offset i64) (param $max i32) (result i32)
      (if (i32.eq (local.get $length) (i32.const {DIGEST}))
        (then
          {reads}))
      ;; err(unknown-bundle)
      (i32.store8 (i32.const {CHUNK}) (i32.const 1))
      (i32.store8 offset=4 (i32.const {CHUNK}) (i32.const 0))
      (i32.const {CHUNK})))
  (core instance $main (instantiate $main))
  (alias core export $main "memory" (core memory $memory))
  (alias core export $main "realloc" (core func $realloc))
  (alias core export $main "list-bundles" (core func $core-list))
  (alias core export $main "read-chunk" (core func $core-read))

  (type $availability (enum "embedded" "resolvable"))
  (type $descriptor (record (field "label" string) (field "manifest-digest" string)
    (field "size" u64) (field "availability" $availability)))
  (type $error (variant (case "unknown-bundle") (case "out-of-range") (case "unavailable" string)))
  (type $descriptors (list $descriptor))
  (type $list-type (func (result $descriptors)))
  (type $bytes (list u8))
  (type $read (result $bytes (error $error)))
  (type $read-type (func (param "manifest-digest" string) (param "offset" u64)
    (param "max-bytes" u32) (result $read)))
  (func $list (type $list-type)
    (canon lift (core func $core-list) (memory $memory) string-encoding=utf8))
  (func $read-chunk (type $read-type)
    (canon lift (core func $core-read) (memory $memory) (realloc $realloc) string-encoding=utf8))

  ;; An exported function may only use exported types: a nested component
  ;; imports the functions and exports them again with named types.
  (component $interface
    (type $availability' (enum "embedded" "resolvable"))
    (import "type-availability" (type $availability (eq $availability')))
    (type $descriptor' (record (field "label" string) (field "manifest-digest" string)
      (field "size" u64) (field "availability" $availability)))
    (import "type-descriptor" (type $descriptor (eq $descriptor')))
    (type $error' (variant (case "unknown-bundle") (case "out-of-range")
      (case "unavailable" string)))
    (import "type-error" (type $error (eq $error')))
    (type $descriptors (list $descriptor))
    (type $list-type (func (result $descriptors)))
    (import "func-list" (func $list (type $list-type)))
    (type $bytes (list u8))
    (type $read (result $bytes (error $error)))
    (type $read-type (func (param "manifest-digest" string) (param "offset" u64)
      (param "max-bytes" u32) (result $read)))
    (import "func-read" (func $read-chunk (type $read-type)))

    (type $availability'' (enum "embedded" "resolvable"))
    (export $out-availability "availability" (type $availability''))
    (type $descriptor'' (record (field "label" string) (field "manifest-digest" string)
      (field "size" u64) (field "availability" $out-availability)))
    (export $out-descriptor "bundle-descriptor" (type $descriptor''))
    (type $error'' (variant (case "unknown-bundle") (case "out-of-range")
      (case "unavailable" string)))
    (export $out-error "read-error" (type $error''))
    (type $out-descriptors (list $out-descriptor))
    (type $out-list-type (func (result $out-descriptors)))
    (export "list-bundles" (func $list) (func (type $out-list-type)))
    (type $out-read (result $bytes (error $out-error)))
    (type $out-read-type (func (param "manifest-digest" string) (param "offset" u64)
      (param "max-bytes" u32) (result $out-read)))
    (export "read-chunk" (func $read-chunk) (func (type $out-read-type))))
  (instance $source (instantiate $interface
    (with "type-availability" (type $availability))
    (with "type-descriptor" (type $descriptor))
    (with "type-error" (type $error))
    (with "func-list" (func $list))
    (with "func-read" (func $read-chunk))))
  (export "magnetar:kernel-source/source@0.1.0" (instance $source)))
"#
    ))
}
