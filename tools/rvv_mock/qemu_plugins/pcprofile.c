/* Per-address instruction profile with vector/scalar split, for RISC-V.
 *
 * hotblocks truncates its report, which once produced per-symbol percentages
 * covering only a third of the executed blocks.  This plugin instead emits one
 * line per executed guest address, so the symbol attribution downstream is
 * complete by construction and can be checked to sum to the total.
 *
 * Output: "<vaddr hex> <exec count> <v|s>" per line.
 */
#include <glib.h>
#include <stdio.h>
#include <inttypes.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct { uint64_t vaddr; uint64_t count; bool vector; } Site;

static GPtrArray *sites;
static GMutex sites_lock;
static char out_path[512];

static void bump(unsigned int cpu_index, void *udata) {
  ((Site *)udata)->count++;
}

/* qemu_plugin_insn_disas() returns "<encoding>  <mnemonic>  <operands>"; every
 * RVV mnemonic starts with 'v' and no RV64GC scalar mnemonic does. */
static bool is_rvv(const char *disas) {
  if (!disas) return false;
  while (*disas == ' ' || *disas == '\t') disas++;
  while (*disas && *disas != ' ' && *disas != '\t') disas++;
  while (*disas == ' ' || *disas == '\t') disas++;
  return *disas == 'v';
}

static void vcpu_tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb) {
  size_t n = qemu_plugin_tb_n_insns(tb);
  for (size_t i = 0; i < n; i++) {
    struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
    char *disas = qemu_plugin_insn_disas(insn);
    Site *site = g_new0(Site, 1);
    site->vaddr = qemu_plugin_insn_vaddr(insn);
    site->vector = is_rvv(disas);
    g_free(disas);
    g_mutex_lock(&sites_lock);
    g_ptr_array_add(sites, site);
    g_mutex_unlock(&sites_lock);
    qemu_plugin_register_vcpu_insn_exec_cb(insn, bump, QEMU_PLUGIN_CB_NO_REGS,
                                           site);
  }
}

static void plugin_exit(qemu_plugin_id_t id, void *p) {
  FILE *f = out_path[0] ? fopen(out_path, "w") : stdout;
  if (!f) return;
  for (guint i = 0; i < sites->len; i++) {
    Site *site = g_ptr_array_index(sites, i);
    if (!site->count) continue;
    fprintf(f, "%" PRIx64 " %" PRIu64 " %c\n", site->vaddr, site->count,
            site->vector ? 'v' : 's');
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
  sites = g_ptr_array_new();
  qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans);
  qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
  return 0;
}
