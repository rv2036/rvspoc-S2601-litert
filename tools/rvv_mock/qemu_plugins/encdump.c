/* Dump a histogram of executed AArch64 instruction encodings.
 *
 * This QEMU build has no capstone, so qemu_plugin_insn_disas() returns an empty
 * string for aarch64 and in-plugin classification is impossible.  AArch64 is
 * fixed-width and its mnemonic is a pure function of the 32-bit encoding, so
 * the encoding histogram is dumped here and disassembled offline with
 * aarch64-linux-gnu-objdump.  Classification then happens on real objdump
 * mnemonics -- the same basis used for RISC-V, where in-plugin disassembly
 * works -- rather than on a hand-rolled decoder.  No load address is involved,
 * so PIE randomisation does not matter.
 */
#include <glib.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct { uint32_t encoding; uint64_t count; } Slot;

static GPtrArray *slots;      /* one Slot per translated instruction */
static GMutex slots_lock;
static char out_path[512];

static void bump(unsigned int cpu_index, void *udata) {
  ((Slot *)udata)->count++;   /* single-threaded guest runs in this harness */
}

static void vcpu_tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb) {
  size_t n = qemu_plugin_tb_n_insns(tb);
  for (size_t i = 0; i < n; i++) {
    struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
    Slot *slot = g_new0(Slot, 1);
    const void *bytes = qemu_plugin_insn_data(insn);
    if (bytes && qemu_plugin_insn_size(insn) == 4) {
      memcpy(&slot->encoding, bytes, 4);
    }
    g_mutex_lock(&slots_lock);
    g_ptr_array_add(slots, slot);
    g_mutex_unlock(&slots_lock);
    qemu_plugin_register_vcpu_insn_exec_cb(insn, bump, QEMU_PLUGIN_CB_NO_REGS,
                                           slot);
  }
}

static void plugin_exit(qemu_plugin_id_t id, void *p) {
  g_autoptr(GHashTable) totals =
      g_hash_table_new(g_direct_hash, g_direct_equal);
  for (guint i = 0; i < slots->len; i++) {
    Slot *slot = g_ptr_array_index(slots, i);
    if (!slot->count) continue;
    gpointer key = GUINT_TO_POINTER(slot->encoding);
    guint64 *acc = g_hash_table_lookup(totals, key);
    if (!acc) { acc = g_new0(guint64, 1); g_hash_table_insert(totals, key, acc); }
    *acc += slot->count;
  }
  FILE *f = out_path[0] ? fopen(out_path, "w") : stdout;
  if (!f) return;
  GHashTableIter iter;
  gpointer key, value;
  g_hash_table_iter_init(&iter, totals);
  while (g_hash_table_iter_next(&iter, &key, &value)) {
    fprintf(f, "%08x %" PRIu64 "\n", GPOINTER_TO_UINT(key), *(guint64 *)value);
  }
  if (out_path[0]) fclose(f);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                           const qemu_info_t *info,
                                           int argc, char **argv) {
  for (int i = 0; i < argc; i++) {
    if (g_str_has_prefix(argv[i], "out=")) {
      g_strlcpy(out_path, argv[i] + 4, sizeof(out_path));
    }
  }
  slots = g_ptr_array_new();
  qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans);
  qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
  return 0;
}
