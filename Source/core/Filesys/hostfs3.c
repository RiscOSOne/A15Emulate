/*
  Copyright (C) 2026 Martin Eastwood
*/

#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "hostfs3.h"

/* RISC OS object types (OS_File 5 and friends) */
#define OBJ_NONE  0
#define OBJ_FILE  1
#define OBJ_DIR   2

/* Untyped files get load/exec addresses; typed files carry the type in
   bits 8-19 of the load address with 0xFFF in the top 12 (PRM 2-16). */
#define LOAD_TYPED(t)   (0xFFF00000u | (((uint32_t) (t) & 0xFFFu) << 8))
#define TYPE_OF_LOAD(l) ((((l) >> 8) & 0xFFFu))
#define IS_TYPED(l)     ((((l) >> 20) & 0xFFFu) == 0xFFFu)

#define FILETYPE_DATA 0xFFD
#define FILETYPE_TEXT 0xFFF

#define MAX_OPEN 32
#define PATH_MAX_LEN 1024

static struct {
	FILE *f;
	int   in_use;
	char  path[PATH_MAX_LEN];      /* host path */
	uint32_t load, exec;
} handles[MAX_OPEN];

static char hostfs3_root[PATH_MAX_LEN];

/* ------------------------------------------------------------------ */
/* Guest memory helpers                                                */
/* ------------------------------------------------------------------ */

static uint8_t
g_rd8(uint32_t addr)
{
	return (uint8_t) mem_read8(addr);
}

static void
g_wr8(uint32_t addr, uint8_t v)
{
	mem_write8(addr, v);
}

static void
g_wr32(uint32_t addr, uint32_t v)
{
	mem_write32(addr, v);
}

/* RISC OS strings from FileSwitch are terminated by CR or NUL, and may
   be terminated by any control character (PRM 2-515). */
static void
g_str(uint32_t addr, char *out, size_t max)
{
	size_t i;

	for (i = 0; i + 1 < max; i++) {
		uint8_t c = g_rd8(addr + (uint32_t) i);

		if (c < 0x20) {
			break;
		}
		out[i] = (char) c;
	}
	out[i] = '\0';
}

/* ------------------------------------------------------------------ */
/* Name mapping                                                        */
/* ------------------------------------------------------------------ */

/* RISC OS <-> host character swaps. Each pair is legal in one namespace
   and reserved in the other, so swapping is reversible. */
static char
swap_char(char c)
{
	switch (c) {
	case '.':  return '/';   /* RISC OS directory separator */
	case '/':  return '.';
	case ':':  return '=';
	case '=':  return ':';
	case '"':  return '~';
	case '~':  return '"';
	case '#':  return '?';
	case '?':  return '#';
	case '*':  return '<';
	case '<':  return '*';
	default:   return c;
	}
}

/* Convert one RISC OS leaf name to its host form (without any type
   suffix, which is added by the caller when creating). */
static void
leaf_ro_to_host(const char *ro, char *host, size_t max)
{
	size_t i;

	for (i = 0; ro[i] != '\0' && i + 1 < max; i++) {
		host[i] = swap_char(ro[i]);
	}
	host[i] = '\0';
}

/* Convert a host leaf name to RISC OS form, stripping any ",xxx" type
   suffix and reporting the type it encoded. */
static void
leaf_host_to_ro(const char *host, char *ro, size_t max, uint32_t *type)
{
	size_t len = strlen(host);
	size_t i;

	*type = 0xFFFFFFFFu;   /* none present */

	if (len > 4 && host[len - 4] == ',') {
		char *end;
		unsigned long t = strtoul(host + len - 3, &end, 16);

		if (*end == '\0' && t <= 0xFFF) {
			*type = (uint32_t) t;
			len -= 4;
		}
	}
	for (i = 0; i < len && i + 1 < max; i++) {
		ro[i] = swap_char(host[i]);
	}
	ro[i] = '\0';
}

/* Map a full RISC OS path ("HostFS3::Disc.$.dir.file" or "$.dir.file")
   to a host path under the root. Returns 0 if the path is unusable. */
static int
path_ro_to_host(const char *ro, char *out, size_t max)
{
	const char *p = ro;
	char work[PATH_MAX_LEN];
	size_t n = 0;

	/* Skip any "fs::disc." or "fs:" prefix FileSwitch left on. */
	{
		const char *colon = strrchr(p, ':');

		if (colon != NULL) {
			p = colon + 1;
		}
	}
	if (*p == '$') {
		p++;
		if (*p == '.') {
			p++;
		}
	}
	/* HostFS3 is exposed as the platform's virtual hard drive 4.  The
	   explicit HostFS3::4.$ spelling is an alias for the served root, not a
	   request for a host directory named "4". */
	if (p[0] == '4' && p[1] == '.' && p[2] == '$') {
		p += 3;
		if (*p == '.') p++;
	}

	/* Refuse anything that tries to climb out of the root. RISC OS
	   spells the parent "^", which must never map to "..". */
	for (const char *q = p; *q != '\0'; q++) {
		if (*q == '^') {
			return 0;
		}
	}

	for (; *p != '\0' && n + 1 < sizeof(work); p++) {
		work[n++] = swap_char(*p);
	}
	work[n] = '\0';

	if (snprintf(out, max, "%s%s%s", hostfs3_root,
	             (work[0] != '\0') ? "/" : "", work) >= (int) max) {
		return 0;
	}
	return 1;
}

/* Find the host file for a RISC OS path, allowing for a ",xxx" suffix
   that the guest name does not carry. Fills in the type if found. */
static int
resolve(const char *ro_path, char *out, size_t max, uint32_t *type)
{
	char base[PATH_MAX_LEN];
	struct stat st;

	*type = 0xFFFFFFFFu;
	if (!path_ro_to_host(ro_path, base, sizeof(base))) {
		return 0;
	}
	if (stat(base, &st) == 0) {
		strncpy(out, base, max - 1);
		out[max - 1] = '\0';
		return 1;
	}

	/* Try the typed forms: scan the parent directory for "<leaf>,xxx". */
	{
		char dir[PATH_MAX_LEN], leaf[PATH_MAX_LEN];
		char *slash = strrchr(base, '/');
		DIR *d;
		const struct dirent *e;
		size_t leaflen;

		if (slash == NULL) {
			return 0;
		}
		leaflen = strlen(slash + 1);
		strncpy(leaf, slash + 1, sizeof(leaf) - 1);
		leaf[sizeof(leaf) - 1] = '\0';
		strncpy(dir, base, sizeof(dir) - 1);
		dir[sizeof(dir) - 1] = '\0';
		dir[slash - base] = '\0';   /* keep only the parent path */

		d = opendir(dir);
		if (d == NULL) {
			return 0;
		}
		while ((e = readdir(d)) != NULL) {
			if (strncmp(e->d_name, leaf, leaflen) == 0 &&
			    e->d_name[leaflen] == ',' &&
			    strlen(e->d_name) == leaflen + 4) {
				char *end;
				unsigned long t = strtoul(e->d_name + leaflen + 1, &end, 16);

				if (*end == '\0' && t <= 0xFFF) {
					*type = (uint32_t) t;
					snprintf(out, max, "%s/%s", dir, e->d_name);
					closedir(d);
					return 1;
				}
			}
		}
		closedir(d);
	}
	return 0;
}

/* Object information for a resolved host path. */
static uint32_t
object_info(const char *host, uint32_t type, uint32_t *load,
            uint32_t *exec, uint32_t *length, uint32_t *attr)
{
	struct stat st;

	if (stat(host, &st) != 0) {
		return OBJ_NONE;
	}
	*attr = 0x03;                       /* read + write */
	*exec = 0;
	if (S_ISDIR(st.st_mode)) {
		*load = 0;
		*length = 0;
		return OBJ_DIR;
	}
	*length = (uint32_t) st.st_size;
	*load = (type <= 0xFFF) ? LOAD_TYPED(type) : LOAD_TYPED(FILETYPE_DATA);
	return OBJ_FILE;
}

/* ------------------------------------------------------------------ */
/* Handles                                                             */
/* ------------------------------------------------------------------ */

static int
handle_alloc(void)
{
	int i;

	for (i = 1; i < MAX_OPEN; i++) {   /* 0 is never a valid handle */
		if (!handles[i].in_use) {
			return i;
		}
	}
	return 0;
}

void
hostfs3_reset(void)
{
	int i;

	for (i = 0; i < MAX_OPEN; i++) {
		if (handles[i].in_use && handles[i].f != NULL) {
			fclose(handles[i].f);
		}
		handles[i].in_use = 0;
		handles[i].f = NULL;
	}
	snprintf(hostfs3_root, sizeof(hostfs3_root), "%shostfs", CoreV5TE_get_datadir());
}

/* ------------------------------------------------------------------ */
/* FSEntry handlers                                                    */
/* ------------------------------------------------------------------ */

static void ok(void)   { arm.reg[cpsr] &= ~VFLAG; }

/* FSEntry_Open: r0 = reason (0 read, 1 create+update, 2 update),
   r1 -> filename, r3 -> special field. Returns r0 = flags, r1 = handle,
   r2 = buffer size, r3 = extent, r4 = allocated size. */
static void
fs_open(void)
{
	char ro[PATH_MAX_LEN], host[PATH_MAX_LEN];
	uint32_t reason = arm.reg[0];
	uint32_t type;
	int h;
	struct stat st;

	g_str(arm.reg[1], ro, sizeof(ro));

	if (!resolve(ro, host, sizeof(host), &type)) {
		if (reason == 0) {
			arm.reg[1] = 0;         /* not found: handle 0 */
			ok();
			return;
		}
		/* Creating: build the host path, defaulting to a data type. */
		if (!path_ro_to_host(ro, host, sizeof(host))) {
			arm.reg[1] = 0;
			ok();
			return;
		}
	}
	if (stat(host, &st) == 0 && S_ISDIR(st.st_mode)) {
		arm.reg[1] = 0;                 /* directories are not opened */
		ok();
		return;
	}

	h = handle_alloc();
	if (h == 0) {
		arm.reg[1] = 0;
		ok();
		return;
	}
	handles[h].f = fopen(host, (reason == 0) ? "rb" : "r+b");
	if (handles[h].f == NULL && reason != 0) {
		handles[h].f = fopen(host, "w+b");
	}
	if (handles[h].f == NULL) {
		arm.reg[1] = 0;
		ok();
		return;
	}
	handles[h].in_use = 1;
	strncpy(handles[h].path, host, sizeof(handles[h].path) - 1);

	fseek(handles[h].f, 0, SEEK_END);
	arm.reg[3] = (uint32_t) ftell(handles[h].f);
	fseek(handles[h].f, 0, SEEK_SET);

	/* Bit 31 read permission, bit 30 write permission (PRM 2-522). */
	arm.reg[0] = (reason == 0) ? 0x80000000u : 0xC0000000u;
	arm.reg[1] = (uint32_t) h;
	arm.reg[2] = 0;                     /* unbuffered: FileSwitch buffers */
	arm.reg[4] = arm.reg[3];
	ok();
}

/* FSEntry_GetBytes: r1 = handle, r2 -> buffer, r3 = count, r4 = offset. */
static void
fs_getbytes(void)
{
	uint32_t h = arm.reg[1], addr = arm.reg[2], n = arm.reg[3], off = arm.reg[4];
	uint8_t *buf;
	size_t got;

	if (h == 0 || h >= MAX_OPEN || !handles[h].in_use) {
		ok();
		return;
	}
	buf = malloc(n ? n : 1);
	if (buf == NULL) {
		ok();
		return;
	}
	fseek(handles[h].f, (long) off, SEEK_SET);
	got = fread(buf, 1, n, handles[h].f);
	for (size_t i = 0; i < got; i++) {
		g_wr8(addr + (uint32_t) i, buf[i]);
	}
	free(buf);
	arm.reg[3] = n - (uint32_t) got;    /* bytes NOT transferred */
	ok();
}

/* FSEntry_PutBytes: r1 = handle, r2 -> buffer, r3 = count, r4 = offset. */
static void
fs_putbytes(void)
{
	uint32_t h = arm.reg[1], addr = arm.reg[2], n = arm.reg[3], off = arm.reg[4];
	uint8_t *buf;

	if (h == 0 || h >= MAX_OPEN || !handles[h].in_use) {
		ok();
		return;
	}
	buf = malloc(n ? n : 1);
	if (buf == NULL) {
		ok();
		return;
	}
	for (uint32_t i = 0; i < n; i++) {
		buf[i] = g_rd8(addr + i);
	}
	fseek(handles[h].f, (long) off, SEEK_SET);
	fwrite(buf, 1, n, handles[h].f);
	fflush(handles[h].f);
	free(buf);
	arm.reg[3] = 0;
	ok();
}

/* FSEntry_Args: r0 = reason, r1 = handle. */
static void
fs_args(void)
{
	uint32_t reason = arm.reg[0], h = arm.reg[1];

	if (h == 0 || h >= MAX_OPEN || !handles[h].in_use) {
		ok();
		return;
	}
	switch (reason) {
	case 0:                             /* read sequential pointer */
		arm.reg[2] = (uint32_t) ftell(handles[h].f);
		break;
	case 1:                             /* write sequential pointer */
		fseek(handles[h].f, (long) arm.reg[2], SEEK_SET);
		break;
	case 2:                             /* read extent */
	case 4: {                           /* read allocated size */
		long here = ftell(handles[h].f);

		fseek(handles[h].f, 0, SEEK_END);
		arm.reg[2] = (uint32_t) ftell(handles[h].f);
		fseek(handles[h].f, here, SEEK_SET);
		break;
	}
	case 3:                             /* write extent */
		fflush(handles[h].f);
		if (ftruncate(fileno(handles[h].f), (long) arm.reg[2]) != 0) {
			/* leave the extent as it was */
		}
		break;
	case 255:                           /* flush */
		fflush(handles[h].f);
		break;
	default:
		break;
	}
	ok();
}

/* FSEntry_Close: r1 = handle, r2/r3 = load/exec to stamp (0 = leave). */
static void
fs_close(void)
{
	uint32_t h = arm.reg[1];

	if (h != 0 && h < MAX_OPEN && handles[h].in_use) {
		fclose(handles[h].f);
		handles[h].f = NULL;
		handles[h].in_use = 0;
	}
	ok();
}

/* FSEntry_File: r0 = reason, r1 -> filename, r2..r5 vary by reason. */
static void
fs_file(void)
{
	char ro[PATH_MAX_LEN], host[PATH_MAX_LEN];
	uint32_t reason = arm.reg[0];
	uint32_t type, load, exec, length, attr, objtype;

	g_str(arm.reg[1], ro, sizeof(ro));

	switch (reason) {
	case 5:                             /* read catalogue information */
	case 255: {                         /* load file */
		if (!resolve(ro, host, sizeof(host), &type)) {
			arm.reg[0] = OBJ_NONE;
			ok();
			return;
		}
		objtype = object_info(host, type, &load, &exec, &length, &attr);
		if (reason == 5) {
			arm.reg[0] = objtype;
			arm.reg[2] = load;
			arm.reg[3] = exec;
			arm.reg[4] = length;
			arm.reg[5] = attr;
			ok();
			return;
		}
		/* Load: r2 = address to load at. */
		{
			FILE *f = fopen(host, "rb");
			uint8_t buf[4096];
			uint32_t addr = arm.reg[2];
			size_t got;

			if (f == NULL) {
				arm.reg[0] = OBJ_NONE;
				ok();
				return;
			}
			while ((got = fread(buf, 1, sizeof(buf), f)) > 0) {
				for (size_t i = 0; i < got; i++) {
					g_wr8(addr++, buf[i]);
				}
			}
			fclose(f);
			arm.reg[0] = OBJ_FILE;
			arm.reg[2] = load;
			arm.reg[3] = exec;
			arm.reg[4] = length;
			arm.reg[5] = attr;
		}
		ok();
		return;
	}

	case 0: {                           /* save file: r2 load, r3 exec,
	                                       r4 start, r5 end */
		FILE *f;
		uint32_t start = arm.reg[4], end = arm.reg[5];
		char typed[PATH_MAX_LEN];

		if (!path_ro_to_host(ro, host, sizeof(host))) {
			ok();
			return;
		}
		if (IS_TYPED(arm.reg[2])) {
			snprintf(typed, sizeof(typed), "%s,%03x", host,
			         TYPE_OF_LOAD(arm.reg[2]));
		} else {
			snprintf(typed, sizeof(typed), "%s", host);
		}
		f = fopen(typed, "wb");
		if (f == NULL) {
			ok();
			return;
		}
		for (uint32_t a = start; a < end; a++) {
			fputc(g_rd8(a), f);
		}
		fclose(f);
		ok();
		return;
	}

	case 6:                             /* delete */
		if (resolve(ro, host, sizeof(host), &type)) {
			struct stat st;

			if (stat(host, &st) == 0) {
				objtype = object_info(host, type, &load, &exec, &length, &attr);
				if (S_ISDIR(st.st_mode)) {
					rmdir(host);
				} else {
					unlink(host);
				}
				arm.reg[0] = objtype;
				arm.reg[2] = load;
				arm.reg[3] = exec;
				arm.reg[4] = length;
				arm.reg[5] = attr;
				ok();
				return;
			}
		}
		arm.reg[0] = OBJ_NONE;
		ok();
		return;

	case 8:                             /* create directory */
		if (path_ro_to_host(ro, host, sizeof(host))) {
			mkdir(host, 0777);
		}
		ok();
		return;

	default:
		/* Reasons we do not implement report "object not found",
		   which FileSwitch treats as a benign miss. */
		arm.reg[0] = OBJ_NONE;
		ok();
		return;
	}
}

/* Compare two host leaf names for the sorted order RISC OS expects
   (case-insensitive, as RISC OS filenames are). */
static int
leafcmp(const void *a, const void *b)
{
	return strcasecmp(*(const char *const *) a, *(const char *const *) b);
}

/* FSEntry_Func 14/15/19 - read directory entries, optionally with the
   object information and (19) the load/exec timestamp. FileSwitch asks
   for `count` entries starting at `offset` and expects back the number
   read and the offset to resume from (-1 when the directory is done).
   PRM 2-556. */
static void
read_dir(int with_info)
{
	char ro[PATH_MAX_LEN], host[PATH_MAX_LEN];
	uint32_t buf = arm.reg[2], count = arm.reg[3];
	uint32_t offset = arm.reg[4], buflen = arm.reg[5];
	uint32_t written = 0, index = 0, addr = buf;
	char *names[4096];
	size_t nnames = 0;
	DIR *d;
	const struct dirent *e;

	g_str(arm.reg[1], ro, sizeof(ro));
	if (!path_ro_to_host(ro, host, sizeof(host))) {
		arm.reg[3] = 0;
		arm.reg[4] = 0xFFFFFFFFu;
		ok();
		return;
	}
	d = opendir(host);
	if (d == NULL) {
		arm.reg[3] = 0;
		arm.reg[4] = 0xFFFFFFFFu;
		ok();
		return;
	}
	while ((e = readdir(d)) != NULL && nnames < 4096) {
		if (e->d_name[0] == '.') {
			continue;               /* host dot-files stay hidden */
		}
		names[nnames++] = strdup(e->d_name);
	}
	closedir(d);
	qsort(names, nnames, sizeof(names[0]), leafcmp);

	for (index = offset; index < nnames && written < count; index++) {
		char roname[PATH_MAX_LEN], full[PATH_MAX_LEN];
		uint32_t type, load, exec, length, attr, objtype;
		size_t namelen;

		leaf_host_to_ro(names[index], roname, sizeof(roname), &type);
		snprintf(full, sizeof(full), "%s/%s", host, names[index]);
		objtype = object_info(full, type, &load, &exec, &length, &attr);
		namelen = strlen(roname) + 1;

		if (with_info) {
			/* load, exec, length, attributes, object type, then the
			   name, the whole record word-aligned. */
			if (addr + 20 + namelen + 4 > buf + buflen) {
				break;
			}
			g_wr32(addr +  0, load);
			g_wr32(addr +  4, exec);
			g_wr32(addr +  8, length);
			g_wr32(addr + 12, attr);
			g_wr32(addr + 16, objtype);
			for (size_t i = 0; i < namelen; i++) {
				g_wr8(addr + 20 + (uint32_t) i, (uint8_t) roname[i]);
			}
			addr += (20 + (uint32_t) namelen + 3) & ~3u;
		} else {
			if (addr + namelen > buf + buflen) {
				break;
			}
			for (size_t i = 0; i < namelen; i++) {
				g_wr8(addr + (uint32_t) i, (uint8_t) roname[i]);
			}
			addr += (uint32_t) namelen;
		}
		written++;
	}
	for (size_t i = 0; i < nnames; i++) {
		free(names[i]);
	}

	arm.reg[3] = written;
	arm.reg[4] = (index >= nnames) ? 0xFFFFFFFFu : index;
	ok();
}

/* FSEntry_Func: r0 = reason. */
static void
fs_func(void)
{
	switch (arm.reg[0]) {
	case 0:                             /* set current directory */
	case 1:                             /* set library directory */
		ok();
		return;

	case 14:                            /* read directory entries */
		read_dir(0);
		return;
	case 15:                            /* ... with object information */
	case 19:                            /* ... and timestamp (same layout) */
		read_dir(1);
		return;

	default:
		ok();
		return;
	}
}

/* FSEntry_GBPB: FileSwitch implements the general byte transfer in terms
   of GetBytes/PutBytes when the filing system declines it, so returning
   "unsupported" here is correct and keeps this module small. */
static void
fs_gbpb(void)
{
	arm.reg[cpsr] |= VFLAG;             /* not supported: let FileSwitch do it */
}

/* ------------------------------------------------------------------ */

int
hostfs3_swi(uint32_t swinum)
{
	if ((swinum & HOSTFS3_TRAP_MASK) != HOSTFS3_TRAP_BASE) {
		return 0;
	}
	if (hostfs3_root[0] == '\0') {
		hostfs3_reset();
	}

	switch (swinum - HOSTFS3_TRAP_BASE) {
	case 0: fs_open();     break;
	case 1: fs_getbytes(); break;
	case 2: fs_putbytes(); break;
	case 3: fs_args();     break;
	case 4: fs_close();    break;
	case 5: fs_file();     break;
	case 6: fs_func();     break;
	case 7: fs_gbpb();     break;
	default: return 0;
	}
	return 1;
}
