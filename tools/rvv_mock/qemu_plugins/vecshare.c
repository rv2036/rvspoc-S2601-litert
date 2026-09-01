/* Symmetric vector-instruction-share plugin for QEMU 8.2 TCG.
 *
 * Classifies every executed guest instruction as vector or scalar from its
 * disassembly text, using one rule per target ISA:
 *   RISC-V   : mnemonic begins with 'v'   (no scalar RV64GC mnemonic does)
 *   AArch64  : an operand names a SIMD register file element, i.e. a token
 *              matching v<N>.<arrangement>, or a q<N> register
 * The same plugin and the same counting path serve both architectures, so the
 * resulting shares are directly comparable; only the per-ISA predicate differs.
 */
#include <glib.h>
#include <stdio.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

static _Atomic uint64_t insn_total;
static _Atomic uint64_t insn_vector;
static char out_path[512];

static void count_scalar(unsigned int cpu_index, void *udata) {
  insn_total++;
}
static void count_vector(unsigned int cpu_index, void *udata) {
  insn_total++;
  insn_vector++;
}

/* qemu/ctype.h shadows the libc header on the plugin include path, so the two
 * character classes the predicates need are spelled out here. */
static bool is_digit(char c) { return c >= '0' && c <= '9'; }
static bool is_alnum(char c) {
  return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/* Plugins are built once for every target, so the ISA predicate is selected at
 * install time from qemu_info_t::target_name rather than by a compile-time
 * TARGET_* macro (which is not visible to plugin code). */
static bool (*is_vector)(const char *disas);

/* qemu_plugin_insn_disas() returns "<hex encoding>  <mnemonic>  <operands>",
 * so the mnemonic starts after the first whitespace-delimited token. */
static const char *mnemonic(const char *disas) {
  while (*disas == ' ' || *disas == '\t') disas++;
  while (*disas && *disas != ' ' && *disas != '\t') disas++;  /* encoding */
  while (*disas == ' ' || *disas == '\t') disas++;
  return disas;
}

/* RISC-V: every RVV mnemonic begins with 'v' and no RV64GC one does. */
static bool is_vector_riscv(const char *disas) {
  return *mnemonic(disas) == 'v';
}

/* AArch64: look for a SIMD register operand such as "v12.4s" or "q3". */
static bool is_vector_aarch64(const char *disas) {
  const char *p = mnemonic(disas);
  for (const char *c = p; *c; ++c) {
    if (c != p && (is_alnum(c[-1]))) continue;  /* operand-token boundary */
    if (c[0] == 'v' && is_digit(c[1])) {
      const char *d = c + 1;
      while (is_digit(*d)) d++;
      if (*d == '.') return true;
    }
    if (c[0] == 'q' && is_digit(c[1])) return true;
  }
  return false;
}

static void vcpu_tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb) {
  size_t n = qemu_plugin_tb_n_insns(tb);
  for (size_t i = 0; i < n; i++) {
    struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
    char *disas = qemu_plugin_insn_disas(insn);
    bool vec = disas && is_vector(disas);
    g_free(disas);
    qemu_plugin_register_vcpu_insn_exec_cb(
        insn, vec ? count_vector : count_scalar,
        QEMU_PLUGIN_CB_NO_REGS, NULL);
  }
}

static void plugin_exit(qemu_plugin_id_t id, void *p) {
  uint64_t total = insn_total, vector = insn_vector;
  g_autoptr(GString) report = g_string_new(NULL);
  g_string_printf(report, "total_insns %" PRIu64 "\nvector_insns %" PRIu64
                  "\nscalar_insns %" PRIu64 "\nvector_share %.4f\n",
                  total, vector, total - vector,
                  total ? 100.0 * (double)vector / (double)total : 0.0);
  if (out_path[0]) {
    FILE *f = fopen(out_path, "w");
    if (f) { fputs(report->str, f); fclose(f); return; }
  }
  qemu_plugin_outs(report->str);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                           const qemu_info_t *info,
                                           int argc, char **argv) {
  for (int i = 0; i < argc; i++) {
    if (g_str_has_prefix(argv[i], "out=")) {
      g_strlcpy(out_path, argv[i] + 4, sizeof(out_path));
    }
  }
  if (info->target_name && g_str_has_prefix(info->target_name, "riscv")) {
    is_vector = is_vector_riscv;
  } else if (info->target_name && g_str_has_prefix(info->target_name, "aarch64")) {
    is_vector = is_vector_aarch64;
  } else {
    fprintf(stderr, "vecshare: unsupported target %s\n",
            info->target_name ? info->target_name : "?");
    return -1;
  }
  qemu_plugin_register_vcpu_tb_trans_cb(id, vcpu_tb_trans);
  qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
  return 0;
}
