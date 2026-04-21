import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
from matplotlib.patches import FancyArrowPatch
import numpy as np
import heapq
from PIL import Image
import os

# Store image
IMG_PATH = os.path.join(os.path.dirname(__file__), "GroceryStore.png")

# Node locations (x, y as percentages of image width/height 0-1)
NODES = {
    "enter_exit": (0.8785, 0.9485),
    "produce_bottom": (0.8785, 0.688),
    "bread_bottom": (0.7852, 0.688),
    "candy_bottom": (0.7073, 0.688),
    "soup_bottom": (0.6364, 0.688),
    "canned_bottom": (0.5749, 0.688),
    "soda_bottom": (0.5024, 0.688),
    "snacks_bottom": (0.4288, 0.688),
    "cereals_bottom": (0.3594, 0.688),
    "frozen_bottom": (0.2863, 0.688),
    "spices_bottom": (0.1645, 0.688),
    "bottom_left": (0.0830, 0.688),
    "checkout1": (0.2863, 0.9485),
    "checkout2": (0.3594, 0.9485),
    "checkout3": (0.4288, 0.9485),
    "checkout4": (0.5024, 0.9485),
    "checkout5": (0.5749, 0.9485),
    "checkout6": (0.6364, 0.9485),
    "eggs": (0.0830, 0.5683),
    "milk": (0.0830, 0.2782),
    "top_left": (0.0830, 0.1288),
    "cheese_spices_top": (0.1645, 0.1288),
    "frozen_top": (0.2863, 0.1288),
    "deli": (0.3292, 0.1288),
    "cereals_top": (0.3594, 0.1288),
    "snacks_top": (0.4288, 0.1288),
    "soda_top": (0.5024, 0.1288),
    "canned_top": (0.5749, 0.1288),
    "soup_top": (0.6364, 0.1288),
    "candy_top": (0.7073, 0.1288),
    "bread_top": (0.7852, 0.1288),
    "produce_top": (0.8785, 0.1288),
    "spices": (0.1645, 0.4084),
    "frozen": (0.2863, 0.4084),
    "cereals": (0.3594, 0.4084),
    "snacks": (0.4288, 0.4084),
    "soda": (0.5024, 0.4084),
    "canned": (0.5749, 0.4084),
    "soup": (0.6364, 0.4084),
    "candy": (0.7073, 0.4084),
    "bread": (0.7852, 0.4084),
    "produce": (0.8785, 0.4084),
}

NODE_LABELS = {
    "enter_exit": "Entrance/Exit",
    "checkout1": "Checkout 1",
    "checkout2": "Checkout 2",
    "checkout3": "Checkout 3",
    "checkout4": "Checkout 4",
    "checkout5": "Checkout 5",
    "checkout6": "Checkout 6",
    "eggs": "Eggs",
    "milk": "Milk",
    "cheese_spices_top": "Cheese",
    "deli": "Deli",
    "soup_top": "Meat, Poultry, Seafood",
    "spices": "Spices",
    "frozen": "Frozen Food",
    "cereals": "Cereals",
    "snacks": "Snacks",
    "soda": "Soda",
    "canned": "Canned Food",
    "soup": "Soup",
    "candy": "Candy",
    "bread": "Bread",
    "produce": "Produce",
}

# Edges
EDGES = [
    # Vertical aisles
    ("top_left", "milk"),
    ("milk", "eggs"),
    ("eggs", "bottom_left"),
    ("cheese_spices_top", "spices"),
    ("spices", "spices_bottom"),
    ("frozen_top", "frozen"),
    ("frozen", "frozen_bottom"),
    ("cereals_top", "cereals"),
    ("cereals", "cereals_bottom"),
    ("snacks_top", "snacks"),
    ("snacks", "snacks_bottom"),
    ("soda_top", "soda"),
    ("soda", "soda_bottom"),
    ("canned_top", "canned"),
    ("canned", "canned_bottom"),
    ("soup_top", "soup"),
    ("soup", "soup_bottom"),
    ("candy_top", "candy"),
    ("candy", "candy_bottom"),
    ("bread_top", "bread"),
    ("bread", "bread_bottom"),
    ("produce_top", "produce"),
    ("produce", "produce_bottom"),
    # Horizontal top row
    ("top_left", "cheese_spices_top"),
    ("cheese_spices_top", "frozen_top"),
    ("frozen_top", "deli"),
    ("deli", "cereals_top"),
    ("cereals_top", "snacks_top"),
    ("snacks_top", "soda_top"),
    ("soda_top", "canned_top"),
    ("canned_top", "soup_top"),
    ("soup_top", "candy_top"),
    ("candy_top", "bread_top"),
    ("bread_top", "produce_top"),
    # Horizontal bottom row
    ("spices_bottom", "bottom_left"),
    ("spices_bottom", "frozen_bottom"),
    ("frozen_bottom", "cereals_bottom"),
    ("cereals_bottom", "snacks_bottom"),
    ("snacks_bottom", "soda_bottom"),
    ("soda_bottom", "canned_bottom"),
    ("canned_bottom", "soup_bottom"),
    ("soup_bottom", "candy_bottom"),
    ("candy_bottom", "bread_bottom"),
    ("bread_bottom", "produce_bottom"),
    # Additional connections
    ("enter_exit", "produce_bottom"),
    ("enter_exit", "bread_bottom"),
    ("enter_exit", "candy_bottom"),
    ("checkout1", "enter_exit"),
    ("checkout2", "enter_exit"),
    ("checkout3", "enter_exit"),
    ("checkout4", "enter_exit"),
    ("checkout5", "enter_exit"),
    ("checkout1", "frozen_bottom"),
    ("checkout2", "cereals_bottom"),
    ("checkout3", "snacks_bottom"),
    ("checkout4", "soda_bottom"),
    ("checkout5", "canned_bottom"),
    ("checkout6", "soup_bottom"),
    ("deli", "frozen_top"),
    ("deli", "cereals_top"),
]

# Searchable categories and route helpers
SEARCHABLE_LABEL_MAP = {}
for node_id, label in NODE_LABELS.items():
    normalized_label = "".join(ch for ch in label.lower() if ch.isalnum() or ch.isspace())
    normalized_id = "".join(ch for ch in node_id.lower() if ch.isalnum() or ch.isspace())
    SEARCHABLE_LABEL_MAP[normalized_label] = node_id
    SEARCHABLE_LABEL_MAP[normalized_id] = node_id

ALIASES = {
    "meat": "soup_top",
    "meat poultry seafood": "soup_top",
}
for alias, node_id in ALIASES.items():
    SEARCHABLE_LABEL_MAP[alias] = node_id

CHECKOUT_NODES = [
    "checkout1", "checkout2", "checkout3",
    "checkout4", "checkout5", "checkout6"
]

def normalize_text(text):
    return "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).strip()

def resolve_search_target(token):
    normalized = normalize_text(token)
    return SEARCHABLE_LABEL_MAP.get(normalized)

def parse_search_targets(raw_input):
    targets = []
    for token in raw_input.split(","):
        token = token.strip()
        if not token:
            continue
        node_id = resolve_search_target(token)
        if node_id is None:
            raise ValueError(
                f"Unknown category '{token}'. Valid categories are: {', '.join(sorted(NODE_LABELS.values()))}"
            )
        if node_id == "enter_exit":
            continue
        if node_id in CHECKOUT_NODES:
            raise ValueError(
                "Checkout nodes are selected automatically. Please enter only shopping categories."
            )
        if node_id not in targets:
            targets.append(node_id)
    if not targets:
        raise ValueError("No valid target categories were entered.")
    return targets

def euclidean_distance(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])

DIRECTED_EDGES = {
    ("checkout1", "enter_exit"),
    ("checkout2", "enter_exit"),
    ("checkout3", "enter_exit"),
    ("checkout4", "enter_exit"),
    ("checkout5", "enter_exit"),
    ("checkout6", "enter_exit"),
}

def build_weighted_graph(edges, directed_edges=None):
    directed_edges = directed_edges or set()
    graph = {}
    for a, b in edges:
        weight = euclidean_distance(NODES[a], NODES[b])
        graph.setdefault(a, {})[b] = weight
        if (a, b) not in directed_edges:
            graph.setdefault(b, {})[a] = weight
    return graph

GRAPH = build_weighted_graph(EDGES, directed_edges=DIRECTED_EDGES)

def shortest_path(graph, start, goal):
    if start == goal:
        return [start]

    dist = {start: 0.0}
    prev = {}
    queue = [(0.0, start)]

    while queue:
        current_dist, node = heapq.heappop(queue)
        if current_dist > dist.get(node, float("inf")):
            continue
        if node == goal:
            break
        for neighbor, weight in graph.get(node, {}).items():
            new_cost = current_dist + weight
            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_cost
                prev[neighbor] = node
                heapq.heappush(queue, (new_cost, neighbor))

    if goal not in dist:
        return None

    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return path

def _closest_checkout_path(start_node):
    best_path = None
    best_cost = float("inf")
    for checkout in CHECKOUT_NODES:
        segment = shortest_path(GRAPH, start_node, checkout)
        if segment is None:
            continue
        cost = sum(GRAPH[segment[i]][segment[i + 1]] for i in range(len(segment) - 1))
        if cost < best_cost:
            best_cost = cost
            best_path = segment
    if best_path is None:
        raise ValueError(f"No checkout route available from {start_node}.")
    return best_path

def build_route(target_ids):
    if not target_ids:
        raise ValueError("No target categories provided.")

    all_nodes = ["enter_exit"] + target_ids + CHECKOUT_NODES
    pair_dist = {}
    pair_path = {}
    for a in all_nodes:
        for b in all_nodes:
            if a == b:
                continue
            path = shortest_path(GRAPH, a, b)
            if path is None:
                continue
            pair_path[(a, b)] = path
            pair_dist[(a, b)] = sum(
                GRAPH[path[i]][path[i + 1]] for i in range(len(path) - 1)
            )

    n = len(target_ids)
    full_mask = (1 << n) - 1
    dp = {}
    prev = {}

    for i, target in enumerate(target_ids):
        if ("enter_exit", target) not in pair_dist:
            raise ValueError(f"No route found from enter_exit to {target}")
        dp[(1 << i, i)] = pair_dist[("enter_exit", target)]
        prev[(1 << i, i)] = None

    for mask in range(1, full_mask + 1):
        for last in range(n):
            if not (mask & (1 << last)):
                continue
            state = (mask, last)
            if state not in dp:
                continue
            cost_so_far = dp[state]
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                if (target_ids[last], target_ids[nxt]) not in pair_dist:
                    continue
                next_state = (mask | (1 << nxt), nxt)
                candidate = cost_so_far + pair_dist[(target_ids[last], target_ids[nxt])]
                if candidate < dp.get(next_state, float("inf")):
                    dp[next_state] = candidate
                    prev[next_state] = last

    best_cost = float("inf")
    best_last = None
    best_checkout = None
    for last in range(n):
        state = (full_mask, last)
        if state not in dp:
            continue
        for checkout in CHECKOUT_NODES:
            if (target_ids[last], checkout) not in pair_dist:
                continue
            if (checkout, "enter_exit") not in pair_dist:
                continue
            candidate = dp[state] + pair_dist[(target_ids[last], checkout)] + pair_dist[(checkout, "enter_exit")]
            if candidate < best_cost:
                best_cost = candidate
                best_last = last
                best_checkout = checkout

    if best_last is None or best_checkout is None:
        raise ValueError("Unable to build a complete shopping route.")

    ordered_targets = []
    mask = full_mask
    last = best_last
    while last is not None:
        ordered_targets.append(target_ids[last])
        prev_last = prev[(mask, last)]
        mask ^= 1 << last
        last = prev_last
    ordered_targets.reverse()

    route = ["enter_exit"]
    for target in ordered_targets:
        segment = pair_path[(route[-1], target)]
        route.extend(segment[1:])

    checkout_segment = pair_path[(route[-1], best_checkout)]
    route.extend(checkout_segment[1:])

    final_segment = pair_path[(best_checkout, "enter_exit")]
    route.extend(final_segment[1:])

    return route

def get_node_display_name(node_id):
    if node_id in NODE_LABELS:
        return NODE_LABELS[node_id]
    if node_id.endswith("_top") or node_id.endswith("_bottom"):
        parent = node_id.rsplit("_", 1)[0]
        return NODE_LABELS.get(parent, parent.replace("_", " ").title())
    return node_id.replace("_", " ").title()

def get_step_label(node_id, target_ids):
    if node_id == "enter_exit":
        return "Entrance / Exit"
    if node_id == "top_left":
        return "Passing through Dairy aisle"
    if node_id == "bottom_left":
        return "Passing through Eggs aisle"
    if node_id.endswith("_bottom"):
        return "Passing through checkout lines"
    if node_id in CHECKOUT_NODES:
        return f"Proceed to {NODE_LABELS.get(node_id, 'checkout')}"

    meat_aisle_tops = {
        "produce_top", "bread_top", "candy_top",
        "soup_top", "canned_top", "soda_top",
    }
    deli_aisle_tops = {"snacks_top", "cereals_top", "frozen_top"}

    if node_id in meat_aisle_tops:
        return "Passing through Meat, Poultry, Seafood aisle"
    if node_id in deli_aisle_tops:
        return "Passing through Deli aisle"

    label = get_node_display_name(node_id)
    if node_id in target_ids:
        return f"Collect {label}"
    if node_id.endswith("_top") or node_id.endswith("_bottom"):
        return f"Passing through {label} aisle"
    return f"Pass through {label}"

# Colors
COL_UNVISITED  = "#C8C8C8"
COL_VISITED    = "#185FA5"
COL_CURRENT    = "#378ADD"
COL_PATH_EDGE  = "#3B6D11"
COL_PLAIN_EDGE = "#AAAAAA"
COL_ITEM_BADGE = "#D4537E"
COL_LABEL_VIS  = "#042C53"
COL_LABEL_CUR  = "#042C53"
COL_LABEL_UNV  = "#555555"

# Graph rendering
def show_graph():
    img = load_store_image()
    fig, ax = plt.subplots(figsize=(14, 9))
    render_store_graph(ax, img)
    plt.show()

def load_store_image():
    try:
        return np.array(Image.open(IMG_PATH))
    except FileNotFoundError:
        print(f"Warning: image not found at {IMG_PATH}")
        print("Running without background image.")
        return None

def render_store_graph(ax, img, route=None, current_step=None, targets=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("auto")
    ax.axis("off")

    if img is not None:
        ax.imshow(img, extent=[0, 1, 1, 0], aspect="auto", alpha=0.85, zorder=0)

    route_edges = set()
    visited_nodes = set()
    current_node = None

    if route is not None:
        current_step = len(route) - 1 if current_step is None else max(0, min(current_step, len(route) - 1))
        current_node = route[current_step]
        visited_nodes = set(route[: current_step + 1])
        for i in range(current_step):
            a, b = route[i], route[i + 1]
            route_edges.add((a, b))
            route_edges.add((b, a))

    for a, b in EDGES:
        xa, ya = NODES[a]
        xb, yb = NODES[b]
        is_path = (a, b) in route_edges
        color = COL_PATH_EDGE if is_path else COL_PLAIN_EDGE
        lw = 2.8 if is_path else 1.0
        alpha = 0.95 if is_path else 0.55
        linestyle = "-" if is_path else (0, (4, 4))
        ax.plot([xa, xb], [ya, yb], color=color, linewidth=lw, alpha=alpha,
                linestyle=linestyle, solid_capstyle="round", zorder=1)

    for nid, (nx, ny) in NODES.items():
        is_current = nid == current_node
        is_visited = nid in visited_nodes and not is_current
        is_target = targets is not None and nid in targets

        if is_current:
            radius = 0.018
            fc = COL_CURRENT
            ec = "#11295A"
            lw = 2.2
        elif is_target and is_visited:
            radius = 0.013
            fc = COL_VISITED
            ec = "#184F98"
            lw = 1.4
        elif is_target:
            radius = 0.013
            fc = COL_ITEM_BADGE
            ec = "#8D2640"
            lw = 1.4
        elif is_visited:
            radius = 0.013
            fc = COL_VISITED
            ec = "#184F98"
            lw = 1.4
        else:
            radius = 0.010
            fc = COL_UNVISITED
            ec = "#777777"
            lw = 1.0

        circle = plt.Circle((nx, ny), radius, fc=fc, ec=ec, linewidth=lw, zorder=3)
        ax.add_patch(circle)

        if is_target:
            badge_color = COL_VISITED if (is_visited or is_current) else COL_ITEM_BADGE
            ax.text(nx, ny - radius - 0.028, "★",
                    ha="center", va="bottom", fontsize=9, color="#FFFFFF",
                    bbox=dict(boxstyle="circle,pad=0.10", fc=badge_color, ec="none"), zorder=4)

        label_text = NODE_LABELS.get(nid, "")
        if label_text:
            if is_current:
                text_color = COL_LABEL_CUR
                fontweight = "bold"
            elif is_visited:
                text_color = COL_LABEL_VIS
                fontweight = "normal"
            else:
                text_color = COL_LABEL_UNV
                fontweight = "normal"
            ax.text(nx, ny + radius + 0.020, label_text,
                    ha="center", va="top", fontsize=6.5, color=text_color,
                    fontweight=fontweight, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.7))

# Main visualiser class
class PathfindingViz:
    def __init__(self, route, target_ids):
        self.route = route
        self.target_ids = set(target_ids)
        self.visible_route_indices = self._compute_visible_route_indices(route)
        self.current_step = 0
        self.total_steps = len(self.visible_route_indices)
        self.img = load_store_image()

        self.fig = plt.figure(figsize=(14, 9), facecolor="#F8F8F6")
        self.fig.canvas.manager.set_window_title("Grocery Store — Shopping Route")

        self.ax = self.fig.add_axes([0.01, 0.12, 0.98, 0.82])
        self.title_ax = self.fig.add_axes([0.01, 0.95, 0.98, 0.04])
        self.counter_ax = self.fig.add_axes([0.80, 0.01, 0.18, 0.06])
        self.legend_ax = self.fig.add_axes([0.01, 0.01, 0.50, 0.06])

        self.ax.axis("off")
        self.title_ax.axis("off")
        self.counter_ax.axis("off")
        self.legend_ax.axis("off")

        self.title_text = self.title_ax.text(
            0.5, 0.5, "", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#1A1A2E",
            transform=self.title_ax.transAxes
        )

        self.counter_text = self.counter_ax.text(
            0.5, 0.5, "", ha="center", va="center",
            fontsize=11, color="#6B7280",
            transform=self.counter_ax.transAxes
        )

        legend_elements = [
            mpatches.Patch(facecolor=COL_VISITED, label="Visited node"),
            mpatches.Patch(facecolor=COL_CURRENT, label="Current node"),
            mpatches.Patch(facecolor=COL_PATH_EDGE, label="Route edge"),
            mpatches.Patch(facecolor=COL_ITEM_BADGE, label="Target"),
        ]
        self.legend_ax.legend(handles=legend_elements, loc="center left",
                              ncol=4, frameon=False, fontsize=9,
                              handlelength=1.0, handleheight=0.8)

        ax_prev = self.fig.add_axes([0.52, 0.015, 0.10, 0.055])
        ax_next = self.fig.add_axes([0.63, 0.015, 0.10, 0.055])
        self.btn_prev = Button(ax_prev, "◀  Prev", color="#FFFFFF", hovercolor="#EAF4FB")
        self.btn_next = Button(ax_next, "Next  ▶", color="#FFFFFF", hovercolor="#EAF4FB")
        self.btn_prev.on_clicked(self._on_prev)
        self.btn_next.on_clicked(self._on_next)
        for btn in (self.btn_prev, self.btn_next):
            btn.label.set_fontsize(11)

        self._draw()

    def _compute_visible_route_indices(self, route):
        seen = set()
        visible = []
        for index, node in enumerate(route):
            if node not in seen or (index == len(route) - 1 and node == "enter_exit"):
                visible.append(index)
                seen.add(node)
        return visible

    def _on_prev(self, _event):
        if self.current_step > 0:
            self.current_step -= 1
            self._draw()

    def _on_next(self, _event):
        if self.current_step < self.total_steps - 1:
            self.current_step += 1
            self._draw()

    def _draw(self):
        self.ax.cla()
        visible_index = self.visible_route_indices[self.current_step]
        render_store_graph(self.ax, self.img, route=self.route,
                           current_step=visible_index, targets=self.target_ids)

        current_node = self.route[visible_index]
        step_label = get_step_label(current_node, self.target_ids)
        self.title_text.set_text(step_label)
        self.counter_text.set_text(f"Step {self.current_step + 1} / {self.total_steps}")

        self.btn_prev.ax.set_visible(self.current_step > 0)
        self.btn_next.ax.set_visible(self.current_step < self.total_steps - 1)
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()

if __name__ == "__main__":
    print("Available categories:")
    for node_id, label in sorted(NODE_LABELS.items(), key=lambda item: item[1]):
        if node_id == "enter_exit" or node_id in CHECKOUT_NODES:
            continue
        print(f" - {label}")
    print("(checkouts are chosen automatically, and entry/exit is always start/end.)")
    raw = input("Enter comma-separated categories to visit: ")
    try:
        selected_targets = parse_search_targets(raw)
    except ValueError as exc:
        print(exc)
        print("Please try again with valid categories.")
    else:
        route = build_route(selected_targets)
        viz = PathfindingViz(route, selected_targets)
        viz.show()