/** A binary PLY with fixed-size vertex rows (3DGS splats) keeping only rows whose label is in `visible`.
 *  Returns `src` itself when nothing is removed or the layout is unexpected, and null when no row is left. */
export function filterPly(src: Uint8Array<ArrayBuffer>, labels: Uint8Array, visible: Set<number>): Uint8Array<ArrayBuffer> | null {
  const head = new TextDecoder().decode(src.subarray(0, 8192));
  const end = head.indexOf('end_header\n') + 'end_header\n'.length;
  const n = Number(/element vertex (\d+)/.exec(head)?.[1]);
  const stride = (src.length - end) / n;
  if (end < 11 || labels.length !== n || !Number.isInteger(stride)) return src;
  const keep: number[] = [];
  for (let i = 0; i < n; i++) if (visible.has(labels[i])) keep.push(i);
  if (!keep.length) return null;
  if (keep.length === n) return src;
  const hdr = new TextEncoder().encode(head.slice(0, end).replace(/element vertex \d+/, `element vertex ${keep.length}`));
  const out = new Uint8Array(hdr.length + keep.length * stride);
  out.set(hdr);
  keep.forEach((i, k) => out.set(src.subarray(end + i * stride, end + (i + 1) * stride), hdr.length + k * stride));
  return out;
}
