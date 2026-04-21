import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import heapq
from PIL import Image
import os

st.set_page_config(page_title="Grocery Store Pathfinder", layout="wide")

# Store image
IMG_PATH = os.path.join(os.path.dirname(__file__), "GroceryStore.png")

# Node locations 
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

EDGES = [
    ("top_left", "milk"), ("milk", "eggs"), ("eggs", "bottom_left"),
    ("cheese_spices_top", "spices"), ("spices", "spices_bottom"),
    ("frozen_top", "frozen"), ("frozen", "frozen_bottom"),
    ("cereals_top", "cereals"), ("cereals", "cereals_bottom"),
    ("snacks_top", "snacks"), ("snacks", "snacks_bottom"),
    ("soda_top", "soda"), ("soda", "soda_bottom"),
    ("canned_top", "canned"), ("canned", "canned_bottom"),
    ("soup_top", "soup"), ("soup", "soup_bottom"),
    ("candy_top", "candy"), ("candy", "candy_bottom"),
    ("bread_top", "bread"), ("bread", "bread_bottom"),
    ("produce_top", "produce"), ("produce", "produce_bottom"),
    ("top_left", "cheese_spices_top"), ("cheese_spices_top", "frozen_top"),
    ("frozen_top", "deli"), ("deli", "cereals_top"),
    ("cereals_top", "snacks_top"), ("snacks_top", "soda_top"),
    ("soda_top", "canned_top"), ("canned_top", "soup_top"),
    ("soup_top", "candy_top"), ("candy_top", "bread_top"),
    ("bread_top", "produce_top"),
    ("spices_bottom", "bottom_left"), ("spices_bottom", "frozen_bottom"),
    ("frozen_bottom", "cereals_bottom"), ("cereals_bottom", "snacks_bottom"),
    ("snacks_bottom", "soda_bottom"), ("soda_bottom", "canned_bottom"),
    ("canned_bottom", "soup_bottom"), ("soup_bottom", "candy_bottom"),
    ("candy_bottom", "bread_bottom"), ("bread_bottom", "produce_bottom"),
    ("enter_exit", "produce_bottom"), ("enter_exit", "bread_bottom"),
    ("enter_exit", "candy_bottom"),
    ("checkout1", "enter_exit"), ("checkout2", "enter_exit"),
    ("checkout3", "enter_exit"), ("checkout4", "enter_exit"),
    ("checkout5", "enter_exit"),
    ("checkout1", "frozen_bottom"), ("checkout2", "cereals_bottom"),
    ("checkout3", "snacks_bottom"), ("checkout4", "soda_bottom"),
    ("checkout5", "canned_bottom"), ("checkout6", "soup_bottom"),
    ("deli", "frozen_top"), ("deli", "cereals_top"),
]

DIRECTED_EDGES = {
    ("checkout1", "enter_exit"), ("checkout2", "enter_exit"),
    ("checkout3", "enter_exit"), ("checkout4", "enter_exit"),
    ("checkout5", "enter_exit"), ("checkout6", "enter_exit"),
}

CHECKOUT_NODES = ["checkout1", "checkout2", "checkout3",
                  "checkout4", "checkout5", "checkout6"]

ALIASES = {"meat": "soup_top", "meat poultry seafood": "soup_top"}

# Searchable label map
SEARCHABLE_LABEL_MAP = {}
for node_id, label in NODE_LABELS.items():
    SEARCHABLE_LABEL_MAP["".join(ch for ch in label.lower() if ch.isalnum() or ch.isspace())] = node_id
    SEARCHABLE_LABEL_MAP["".join(ch for ch in node_id.lower() if ch.isalnum() or ch.isspace())] = node_id
for alias, nid in ALIASES.items():
    SEARCHABLE_LABEL_MAP[alias] = nid

# Graph
def euclidean_distance(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])

def build_weighted_graph(edges, directed_edges=None):
    directed_edges = directed_edges or set()
    graph = {}
    for a, b in edges:
        w = euclidean_distance(NODES[a], NODES[b])
        graph.setdefault(a, {})[b] = w
        if (a, b) not in directed_edges:
            graph.setdefault(b, {})[a] = w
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

def build_route(target_ids):
    all_nodes = ["enter_exit"] + target_ids + CHECKOUT_NODES
    pair_dist, pair_path = {}, {}
    for a in all_nodes:
        for b in all_nodes:
            if a == b:
                continue
            path = shortest_path(GRAPH, a, b)
            if path is None:
                continue
            pair_path[(a, b)] = path
            pair_dist[(a, b)] = sum(GRAPH[path[i]][path[i+1]] for i in range(len(path)-1))

    n = len(target_ids)
    full_mask = (1 << n) - 1
    dp, prev = {}, {}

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
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                if (target_ids[last], target_ids[nxt]) not in pair_dist:
                    continue
                next_state = (mask | (1 << nxt), nxt)
                candidate = dp[state] + pair_dist[(target_ids[last], target_ids[nxt])]
                if candidate < dp.get(next_state, float("inf")):
                    dp[next_state] = candidate
                    prev[next_state] = last

    best_cost, best_last, best_checkout = float("inf"), None, None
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

    if best_last is None:
        raise ValueError("Unable to build a complete shopping route.")

    ordered_targets = []
    mask, last = full_mask, best_last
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
    route.extend(pair_path[(route[-1], best_checkout)][1:])
    route.extend(pair_path[(best_checkout, "enter_exit")][1:])
    return route

# Step helpers
def compute_visible_route_indices(route):
    seen, visible = set(), []
    for index, node in enumerate(route):
        if node not in seen or (index == len(route) - 1 and node == "enter_exit"):
            visible.append(index)
            seen.add(node)
    return visible

def get_node_display_name(node_id):
    if node_id in NODE_LABELS:
        return NODE_LABELS[node_id]
    if node_id.endswith("_top") or node_id.endswith("_bottom"):
        parent = node_id.rsplit("_", 1)[0]
        return NODE_LABELS.get(parent, parent.replace("_", " ").title())
    return node_id.replace("_", " ").title()

def get_step_label(node_id, target_ids):
    if node_id == "enter_exit":
        return "🚪 Entrance / Exit"
    if node_id == "top_left":
        return "↕ Passing through Dairy aisle"
    if node_id == "bottom_left":
        return "↕ Passing through Eggs aisle"
    if node_id.endswith("_bottom"):
        return "↔ Passing through checkout lines"
    if node_id in CHECKOUT_NODES:
        return f"🛒 Proceed to {NODE_LABELS.get(node_id, 'checkout')}"
    meat_tops = {"produce_top", "bread_top", "candy_top", "soup_top", "canned_top", "soda_top"}
    deli_tops = {"snacks_top", "cereals_top", "frozen_top"}
    if node_id in meat_tops:
        return "↔ Passing through Meat, Poultry, Seafood aisle"
    if node_id in deli_tops:
        return "↔ Passing through Deli aisle"
    label = get_node_display_name(node_id)
    if node_id in target_ids:
        return f"⭐ Collect {label}"
    if node_id.endswith("_top") or node_id.endswith("_bottom"):
        return f"↕ Passing through {label} aisle"
    return f"→ Pass through {label}"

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

@st.cache_data
def load_store_image():
    try:
        return np.array(Image.open(IMG_PATH))
    except FileNotFoundError:
        return None

def render_store_graph(ax, img, route=None, current_step=None, targets=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("auto")
    ax.axis("off")

    if img is not None:
        ax.imshow(img, extent=[0, 1, 1, 0], aspect="auto", alpha=0.85, zorder=0)

    route_edges, visited_nodes, current_node = set(), set(), None
    if route is not None:
        current_step = len(route) - 1 if current_step is None else max(0, min(current_step, len(route) - 1))
        current_node = route[current_step]
        visited_nodes = set(route[:current_step + 1])
        for i in range(current_step):
            a, b = route[i], route[i + 1]
            route_edges.add((a, b))
            route_edges.add((b, a))

    for a, b in EDGES:
        xa, ya = NODES[a]
        xb, yb = NODES[b]
        is_path = (a, b) in route_edges
        ax.plot([xa, xb], [ya, yb],
                color=COL_PATH_EDGE if is_path else COL_PLAIN_EDGE,
                linewidth=2.8 if is_path else 1.0,
                alpha=0.95 if is_path else 0.55,
                linestyle="-" if is_path else (0, (4, 4)),
                solid_capstyle="round", zorder=1)

    for nid, (nx, ny) in NODES.items():
        is_current = nid == current_node
        is_visited = nid in visited_nodes and not is_current
        is_target = targets is not None and nid in targets

        if is_current:
            radius, fc, ec, lw = 0.018, COL_CURRENT, "#11295A", 2.2
        elif is_target and is_visited:
            radius, fc, ec, lw = 0.013, COL_VISITED, "#184F98", 1.4
        elif is_target:
            radius, fc, ec, lw = 0.013, COL_ITEM_BADGE, "#8D2640", 1.4
        elif is_visited:
            radius, fc, ec, lw = 0.013, COL_VISITED, "#184F98", 1.4
        else:
            radius, fc, ec, lw = 0.010, COL_UNVISITED, "#777777", 1.0

        circle = plt.Circle((nx, ny), radius, fc=fc, ec=ec, linewidth=lw, zorder=3)
        ax.add_patch(circle)

        if is_target:
            badge_color = COL_VISITED if (is_visited or is_current) else COL_ITEM_BADGE
            ax.text(nx, ny - radius - 0.028, "★",
                    ha="center", va="bottom", fontsize=9, color="#FFFFFF",
                    bbox=dict(boxstyle="circle,pad=0.10", fc=badge_color, ec="none"), zorder=4)

        label_text = NODE_LABELS.get(nid, "")
        if label_text:
            text_color = COL_LABEL_CUR if is_current else (COL_LABEL_VIS if is_visited else COL_LABEL_UNV)
            fontweight = "bold" if is_current else "normal"
            ax.text(nx, ny + radius + 0.020, label_text,
                    ha="center", va="top", fontsize=6.5, color=text_color,
                    fontweight=fontweight, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.7))

# Streamlit UI
def main():
    st.title("🛒 Grocery Store Pathfinder")
    st.markdown("Select the sections you need to visit and get the optimal route through the store.")

    img = load_store_image()

    # Sidebar: item selection
    with st.sidebar:
        st.header("🗒️ Shopping List")
        selectable = {
            nid: label for nid, label in NODE_LABELS.items()
            if nid not in CHECKOUT_NODES and nid != "enter_exit"
        }
        selected_ids = st.multiselect(
            "Select sections to visit:",
            options=list(selectable.keys()),
            format_func=lambda nid: selectable[nid],
            placeholder="Choose sections..."
        )
        go = st.button("Find Best Route", type="primary", use_container_width=True)

    # Session state
    if "route" not in st.session_state:
        st.session_state.route = None
        st.session_state.visible_indices = []
        st.session_state.step = 0
        st.session_state.targets = set()

    if go:
        if not selected_ids:
            st.sidebar.error("Please select at least one section.")
        else:
            try:
                route = build_route(selected_ids)
                st.session_state.route = route
                st.session_state.visible_indices = compute_visible_route_indices(route)
                st.session_state.step = 0
                st.session_state.targets = set(selected_ids)
            except ValueError as e:
                st.error(str(e))

    # Display
    if st.session_state.route:
        route = st.session_state.route
        vis_indices = st.session_state.visible_indices
        total_steps = len(vis_indices)
        step = st.session_state.step
        visible_index = vis_indices[step]
        current_node = route[visible_index]

        # Step label
        step_label = get_step_label(current_node, st.session_state.targets)
        st.subheader(step_label)

        # Navigation
        col1, col2, col3 = st.columns([1, 3, 1])
        with col1:
            if st.button("◀ Prev", disabled=(step == 0), use_container_width=True):
                st.session_state.step -= 1
                st.rerun()
        with col2:
            st.markdown(
                f"<div style='text-align:center;color:#6B7280;padding-top:6px;'>Step {step + 1} / {total_steps}</div>",
                unsafe_allow_html=True
            )
        with col3:
            if st.button("Next ▶", disabled=(step == total_steps - 1), use_container_width=True):
                st.session_state.step += 1
                st.rerun()

        # Map
        fig, ax = plt.subplots(figsize=(14, 9), facecolor="#F8F8F6")
        render_store_graph(ax, img, route=route,
                           current_step=visible_index,
                           targets=st.session_state.targets)

        legend_elements = [
            mpatches.Patch(facecolor=COL_VISITED, label="Visited"),
            mpatches.Patch(facecolor=COL_CURRENT, label="Current location"),
            mpatches.Patch(facecolor=COL_PATH_EDGE, label="Route"),
            mpatches.Patch(facecolor=COL_ITEM_BADGE, label="Target section"),
        ]
        ax.legend(handles=legend_elements, loc="lower left",
                  ncol=4, frameon=True, fontsize=9,
                  handlelength=1.0, handleheight=0.8,
                  bbox_to_anchor=(0.0, -0.05))

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Steps summary in sidebar
        with st.sidebar:
            st.markdown("---")
            st.markdown("**📋 Full Route**")
            for i, idx in enumerate(vis_indices):
                node = route[idx]
                label = get_step_label(node, st.session_state.targets)
                if i == step:
                    st.markdown(f"**→ {label}**")
                else:
                    st.markdown(f"&nbsp;&nbsp;&nbsp;{label}", unsafe_allow_html=True)
    else:
        # Show blank map
        fig, ax = plt.subplots(figsize=(14, 9), facecolor="#F8F8F6")
        render_store_graph(ax, img)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.info("👈 Select sections from the sidebar and click **Find Best Route** to get started.")

if __name__ == "__main__":
    main()