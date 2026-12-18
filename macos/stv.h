#ifndef STV_H
#define STV_H

#ifdef __cplusplus
extern "C" {
#endif

/* Visualizes a Hugging Face model link. Returns a malloc'd, null-terminated
   JSON string owned by the caller (free with stv_free_string), or NULL on
   failure (see stv_last_error). Blocks until done; safe for concurrent calls. */
char *stv_visualize(const char *url);

/* Last error message for the calling thread (never NULL). */
const char *stv_last_error(void);

/* Frees a string previously returned by stv_visualize. */
void stv_free_string(char *s);

#ifdef __cplusplus
}
#endif

#endif /* STV_H */
