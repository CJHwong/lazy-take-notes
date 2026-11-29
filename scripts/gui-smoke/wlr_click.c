// One virtual pointer session that moves, then optionally clicks. wlrctl's
// separate move and click runs each create a new virtual pointer. A new
// pointer without a motion never enters the surface, so its click goes
// nowhere. This tool keeps one pointer, moves, then presses and releases.
//
// usage: wlr_click <x> <y>          move and click
//        wlr_click move <x> <y>     move only, to park the pointer
//        wlr_click drag <x1> <y1> <x2> <y2>  press, move, release
#include <linux/input-event-codes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

#include "wlr-virtual-pointer-unstable-v1-client-protocol.h"

static struct wl_seat *seat;
static struct zwlr_virtual_pointer_manager_v1 *manager;

static uint32_t now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint32_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

static void seat_capabilities(void *data, struct wl_seat *seat, uint32_t caps) {
}

static void seat_name(void *data, struct wl_seat *seat, const char *name) {}

static const struct wl_seat_listener seat_listener = {
    .capabilities = seat_capabilities,
    .name = seat_name,
};

static void registry_global(void *data, struct wl_registry *registry,
                            uint32_t name, const char *interface,
                            uint32_t version) {
  if (strcmp(interface, wl_seat_interface.name) == 0) {
    seat = wl_registry_bind(registry, name, &wl_seat_interface, 5);
    wl_seat_add_listener(seat, &seat_listener, NULL);
  } else if (strcmp(interface,
                    zwlr_virtual_pointer_manager_v1_interface.name) == 0) {
    manager = wl_registry_bind(
        registry, name, &zwlr_virtual_pointer_manager_v1_interface, 1);
  }
}

static void registry_remove(void *data, struct wl_registry *registry,
                            uint32_t name) {}

static const struct wl_registry_listener registry_listener = {
    .global = registry_global,
    .global_remove = registry_remove,
};

static void move(struct zwlr_virtual_pointer_v1 *pointer, int dx, int dy) {
  zwlr_virtual_pointer_v1_motion(pointer, now_ms(), wl_fixed_from_int(dx),
                                 wl_fixed_from_int(dy));
  zwlr_virtual_pointer_v1_frame(pointer);
}

static void button(struct zwlr_virtual_pointer_v1 *pointer, uint32_t state) {
  zwlr_virtual_pointer_v1_button(pointer, now_ms(), BTN_LEFT, state);
  zwlr_virtual_pointer_v1_frame(pointer);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s [move] <x> <y>\n", argv[0]);
    return 2;
  }
  int with_click = 1;
  int with_drag = 0;
  int first = 1;
  if (strcmp(argv[1], "move") == 0) {
    with_click = 0;
    first = 2;
  } else if (strcmp(argv[1], "drag") == 0) {
    with_click = 0;
    with_drag = 1;
    first = 2;
  }
  if ((with_drag && argc != 6) ||
      (!with_drag && ((with_click && argc != 3) || (!with_click && argc != 4)))) {
    fprintf(stderr, "usage: %s [move] <x> <y>  |  %s drag <x1> <y1> <x2> <y2>\n", argv[0], argv[0]);
    return 2;
  }
  int x = atoi(argv[first]);
  int y = atoi(argv[first + 1]);
  int x2 = with_drag ? atoi(argv[first + 2]) : 0;
  int y2 = with_drag ? atoi(argv[first + 3]) : 0;

  struct wl_display *display = wl_display_connect(NULL);
  if (!display) {
    fprintf(stderr, "wlr_click: cannot connect to the compositor\n");
    return 1;
  }
  struct wl_registry *registry = wl_display_get_registry(display);
  wl_registry_add_listener(registry, &registry_listener, NULL);
  wl_display_roundtrip(display);
  if (!manager || !seat) {
    fprintf(stderr, "wlr_click: the compositor lacks the wlr virtual pointer "
                    "protocol or a seat\n");
    return 1;
  }

  struct zwlr_virtual_pointer_v1 *pointer =
      zwlr_virtual_pointer_manager_v1_create_virtual_pointer(manager, seat);

  // Clamp the cursor to the top-left corner, then land on the target. The
  // seat cursor position before this run is not known.
  move(pointer, -4000, -4000);
  wl_display_roundtrip(display);
  usleep(100000);
  move(pointer, x, y);
  wl_display_roundtrip(display);
  usleep(150000);

  if (with_drag) {
    button(pointer, WL_POINTER_BUTTON_STATE_PRESSED);
    wl_display_roundtrip(display);
    usleep(100000);
    // Move in steps, so the compositor's interactive move follows the pointer.
    for (int i = 0; i < 10; i++) {
      move(pointer, (x2 - x) / 10, (y2 - y) / 10);
      wl_display_roundtrip(display);
      usleep(30000);
    }
    button(pointer, WL_POINTER_BUTTON_STATE_RELEASED);
    wl_display_roundtrip(display);
    usleep(100000);
  }

  if (with_click) {
    button(pointer, WL_POINTER_BUTTON_STATE_PRESSED);
    wl_display_roundtrip(display);
    usleep(100000);
    button(pointer, WL_POINTER_BUTTON_STATE_RELEASED);
    wl_display_roundtrip(display);
    usleep(100000);
  }

  zwlr_virtual_pointer_v1_destroy(pointer);
  wl_display_disconnect(display);
  return 0;
}
