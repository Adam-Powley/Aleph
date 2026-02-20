# Display.py
# NetworkDisplay.py
import sys
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTextBrowser, QSlider, QLabel,
    QDialog, QComboBox, QPushButton, QDialogButtonBox
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import RegularPolygon
import scipy

# Project imports (replace with actual paths)
from Interaction import Hill, HillGate, Interaction
import Entropy
import type_info

# -------------------- Slider Dialog --------------------
class ParamSliderDialog(QDialog):
    def __init__(self, param_name, current_value, values_list, on_change):
        super().__init__()
        self.setWindowTitle(f"Adjust '{param_name}'")
        layout = QVBoxLayout(self)
        self.param_name = param_name
        self.on_change = on_change

        self.label = QLabel(f"{param_name}: {current_value}")
        layout.addWidget(self.label)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(0, len(values_list) - 1))

        idx = values_list.index(current_value)

        self.slider.setValue(idx)
        self.values = values_list
        self.slider.valueChanged.connect(self.update_value)
        layout.addWidget(self.slider)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def update_value(self, index):
        if index < 0 or index >= len(self.values):
            return
        new_val = self.values[index]
        self.label.setText(f"{self.param_name}: {new_val}")
        self.on_change(self.param_name, new_val)


# -------------------- Dropdown Dialog --------------------
class ParamDropdownDialog(QDialog):
    def __init__(self, param_name, current_value, values_list, on_change):
        super().__init__()
        self.setWindowTitle(f"Select '{param_name}'")
        layout = QVBoxLayout(self)
        self.param_name = param_name
        self.on_change = on_change

        self.combo = QComboBox()
        self.combo.addItems(values_list)
        if current_value in values_list:
            self.combo.setCurrentText(current_value)
        layout.addWidget(QLabel(f"{param_name}:"))
        layout.addWidget(self.combo)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _accept(self):
        val = self.combo.currentText()
        self.on_change(self.param_name, val)
        self.accept()

# -------------------- NetworkDisplay Class --------------------
class NetworkDisplay(QWidget):
    def __init__(self, scale_or_simulation, arrow_styles):
        super().__init__()
        self.arrow_styles = arrow_styles
        self.simulation = None
        self.scale = None
        self.info_mode = "parameters"

        if hasattr(scale_or_simulation, "model") and hasattr(scale_or_simulation, "run_sim"):
            self.simulation = scale_or_simulation
            model = getattr(self.simulation, "model", None)
            self.scale = getattr(model, "system", None) or (model.scales[0] if getattr(model, "scales", None) else None)
        else:
            self.scale = scale_or_simulation

        if self.scale is None:
            raise ValueError("No scale could be determined from provided object")

        # type_info ranges
        self.agent_ranges = type_info.agent_ranges
        self.interaction_ranges = type_info.interaction_ranges

        # Layout
        layout = QHBoxLayout(self)
        self.figure = Figure(figsize=(6, 6))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.info_container = QWidget()
        self.info_layout = QVBoxLayout(self.info_container)

        # Agent info browser
        self.agent_info_box = QTextBrowser()
        self.agent_info_box.setReadOnly(True)
        self.agent_info_box.setOpenLinks(False)
        self.agent_info_box.setMinimumWidth(420)
        self.agent_info_box.anchorClicked.connect(self.handle_param_click)

        # Buttons
        self.add_interaction_btn = QPushButton("➕ Add Interaction")
        self.add_interaction_btn.clicked.connect(self.add_interaction)
        self.add_interaction_btn.setVisible(False)

        self.delete_interaction_btn = QPushButton("🗑 Delete Interaction")
        self.delete_interaction_btn.clicked.connect(self.delete_interaction)
        self.delete_interaction_btn.setVisible(False)

        self.run_sim_btn = QPushButton("▶ Run Simulation")
        self.run_sim_btn.clicked.connect(self.run_simulation)
        self.run_sim_btn.setVisible(self.simulation is not None)

        self.info_layout.addWidget(self.agent_info_box)
        self.info_layout.addWidget(self.add_interaction_btn)
        self.info_layout.addWidget(self.delete_interaction_btn)
        self.info_layout.addWidget(self.run_sim_btn)
        layout.addWidget(self.info_container)

        # Rotation slider
        self.slider_label = QLabel("Rotation:")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(360)
        self.slider.setValue(0)
        self.slider.setTickInterval(1)
        slider_layout = QVBoxLayout()
        slider_layout.addWidget(self.slider_label)
        slider_layout.addWidget(self.slider)
        layout.addLayout(slider_layout)

        # Internal state
        self.circle_radius = 0.6
        self.node_positions = {}
        self.node_info = {}
        self.edge_positions = {}
        self.interaction_links = {}
        self.current_target = None
        self.current_target_net_id = None
        self.current_target_net_index = None
        self.current_selected_interaction = None

        self.slider.valueChanged.connect(self.draw_networks)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.interaction_positions = {}
        self.interaction_info = {}
        self.current_selected_interaction = None


        # ---------------- Initial value editor ----------------
        self.initial_values = {}
        if self.simulation:
            agents = self.simulation.model.system.get_agents()
            for agent in agents:
                # default initial value between 0.0–1.0
                self.initial_values[agent.get_name()] = getattr(agent, 'value', 0.0)

        self.draw_networks()
    
    def display_interaction_parameters(self, inter):
        self.add_interaction_btn.setVisible(False)
        self.delete_interaction_btn.setVisible(True)
        self.interaction_links.clear()

        text = "<b>Interaction Parameters:</b><br>"
        text += f"<i>Type:</i> {inter.__class__.__name__}<br><br>"

        inputs = self._get_interaction_inputs(inter)
        outputs = self._get_interaction_outputs(inter)

        text += "<i>Inputs:</i><br>"
        if inputs:
            for a in inputs:
                text += f"&nbsp;&nbsp;{a.get_name()}<br>"
        else:
            text += "&nbsp;&nbsp;(none)<br>"

        text += "<br><i>Outputs:</i><br>"
        if outputs:
            for a in outputs:
                text += f"&nbsp;&nbsp;{a.get_name()}<br>"
        else:
            text += "&nbsp;&nbsp;(none)<br>"

        text += "<br>"

        for key, val in inter.get_params().items():
            link_id = f"param:{id(inter)}:{key}"
            self.interaction_links[link_id] = {
                "type": "param",
                "interaction": inter,
                "param": key
            }
            text += f'<a href="{link_id}">{key}</a>: {val}<br>'

        self.agent_info_box.setHtml(text)
    
    def show_heuristics_from_simulation(self):
        if not self.simulation:
            return

        self.info_mode = "heuristics"

        t = self.simulation.get_time()
        y = self.simulation.get_results()
        system = self.simulation.model.system

        heuristics = self.compute_heuristics(t, y, system)
        self.display_heuristics(heuristics)
    
    def compute_heuristics(self, t, y, system):
        heuristics = {}

        agents = system.get_agents()
        interactions = system.get_interactions()
        #ant_heur = Entropy.Ant()
        #ant_heur

        # ---- Agent heuristics ----
        for i, agent in enumerate(agents):
            series = y[:, i]
            heuristics[f"Agent {agent.get_name()}"] = {
                "mean": float(series.mean()),
                "max": float(series.max()),
                "final": float(series[-1]),
                "fourier": scipy.fft.fft(series),
                "etropy": Entropy.series_entropy(str(series))
            }

        # ---- Interaction heuristics ----
        for inter in interactions:
            heuristics[f"Interaction {inter.__class__.__name__}"] = {
                "inputs": [a.get_name() for a in self._get_interaction_inputs(inter)],
                "outputs": [a.get_name() for a in self._get_interaction_outputs(inter)],
            }

        return heuristics
    
    def display_heuristics(self, heuristics):
        self.add_interaction_btn.setVisible(False)
        self.delete_interaction_btn.setVisible(False)

        html = "<b>Simulation Heuristics</b><br><br>"

        for section, values in heuristics.items():
            html += f"<u>{section}</u><br>"
            for k, v in values.items():
                html += f"&nbsp;&nbsp;{k}: {v}<br>"
            html += "<br>"

        html += '<a href="back_to_params">⬅ Back to parameters</a>'
        self.agent_info_box.setHtml(html)
    
    def handle_param_click(self, link):
        link_str = link.toString()

        if link_str == "back_to_params":
            self.info_mode = "parameters"
            if self.current_target:
                self.display_parameters(self.current_target)
            elif self.current_selected_interaction:
                self.display_interaction_parameters(self.current_selected_interaction)
            else:
                self.agent_info_box.clear()
            return


    # -------------------- Sync edited scale to simulation --------------------
    def sync_simulation(self):
        if not self.simulation or not self.scale:
            return

        model = getattr(self.simulation, "model", None)
        if model is None:
            return

        old_y0 = getattr(self.simulation, "y0", None)
        model.system = self.scale
        if hasattr(model, "build_ode"):
            model.build_ode()

        # Use updated initial values from agents
        agents = model.system.get_agents()
        self.simulation.y0 = np.array([self.initial_values.get(agent.get_name(), getattr(agent, "value", 0.0)) for agent in agents])

    # -------------------- Draw network --------------------
    def _get_networks(self):
        s = self.scale
        if hasattr(s, "get_networks"):
            return s.get_networks()
        return [s]
    
    def _get_interaction_inputs(self, inter):
        if hasattr(inter, "get_inputs"):
            return inter.get_inputs() or []
        inp = inter.get_input() if hasattr(inter, "get_input") else None
        return [inp] if inp else []

    def _get_interaction_outputs(self, inter):
        if hasattr(inter, "get_outputs"):
            return inter.get_outputs() or []
        out = inter.get_output() if hasattr(inter, "get_output") else None
        return [out] if out else []


    def draw_networks(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_aspect('equal')
        ax.axis('off')

        networks = self._get_networks()
        num_networks = len(networks) if networks else 1
        rotation_angle_rad = np.deg2rad(self.slider.value())
        self.node_positions.clear()
        self.node_info.clear()
        self.edge_positions.clear()

        network_radius = 5
        node_radius = 3
        network_positions = {}
        if num_networks > 0:
            network_positions = {
                i: (network_radius * np.cos(2 * np.pi * i / num_networks),
                    network_radius * np.sin(2 * np.pi * i / num_networks))
                for i in range(num_networks)
            }
        # Draw nodes
        for net_idx, network in enumerate(networks):
            try:
                num_nodes = network.get_volume()
            except Exception:
                continue
            center_x, center_y = network_positions.get(net_idx, (0, 0))
            for node_idx in range(num_nodes):
                angle = 2 * np.pi * node_idx / num_nodes + rotation_angle_rad
                x = center_x + node_radius * np.cos(angle)
                y = center_y + node_radius * np.sin(angle)
                key = (net_idx, node_idx)
                self.node_positions[key] = (x, y)
                try:
                    agent = network.get_agent(node_idx)
                except Exception:
                    agent = None
                self.node_info[(x, y)] = {"agent": agent, "net_id": net_idx, "net_index": node_idx}
                agent_name = agent.get_name() if agent else f"{net_idx}:{node_idx}"
                ax.add_patch(Circle((x, y), self.circle_radius, color="lightgreen", ec="black"))
                ax.text(x, y, agent_name, ha="center", va="center", fontsize=8)
            
        # -------------------- Draw interaction nodes + edges --------------------
        self.interaction_positions.clear()
        self.interaction_info.clear()

        for net_idx, network in enumerate(networks):
            try:
                interactions = network.get_interactions()
            except Exception:
                continue

            for inter in interactions:
                inputs = self._get_interaction_inputs(inter)
                outputs = self._get_interaction_outputs(inter)

                # Collect all connected agent positions
                pts = []
                for agent in inputs + outputs:
                    key = (agent.net_id, agent.net_index)
                    if key in self.node_positions:
                        pts.append(self.node_positions[key])

                if not pts:
                    continue


                # Centroid
                xs, ys = zip(*pts)
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)

                # Radial offset inward
                r = np.hypot(cx, cy) or 1
                cx -= 0.8 * cx / r
                cy -= 0.8 * cy / r


                self.interaction_positions[id(inter)] = (cx, cy)
                self.interaction_info[(cx, cy)] = inter

                # Draw interaction node (diamond)
                ax.add_patch(
                    RegularPolygon(
                        (cx, cy),
                        numVertices=4,
                        radius=0.45,
                        orientation=np.pi / 4,
                        facecolor="lightblue",
                        edgecolor="black",
                        lw=1.2
                    )
                )

                ax.text(cx, cy, inter.__class__.__name__,
                        fontsize=6, ha="center", va="center")

                style = self.arrow_styles.get(
                    inter.get_hill_type() if hasattr(inter, "get_hill_type") else None,
                    {"color": "gray", "linestyle": "solid", "arrowstyle": "->"}
                )

                # Draw input arrows: agent -> interaction
                for agent in inputs:
                    key = (agent.net_id, agent.net_index)
                    if key not in self.node_positions:
                        continue
                    ax.annotate(
                        "",
                        xy=(cx, cy),
                        xytext=self.node_positions[key],
                        arrowprops=dict(
                            arrowstyle="->",
                            lw=1.0,
                            color=style["color"],
                            linestyle=style["linestyle"]
                        )
                    )

                # Draw output arrows: interaction -> agent
                for agent in outputs:
                    key = (agent.net_id, agent.net_index)
                    if key not in self.node_positions:
                        continue
                    ax.annotate(
                        "",
                        xy=self.node_positions[key],
                        xytext=(cx, cy),
                        arrowprops=dict(
                            arrowstyle=style["arrowstyle"],
                            lw=1.6,
                            color=style["color"],
                            linestyle=style["linestyle"]
                        )
                    )


        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        self.canvas.draw()

    # -------------------- Node click --------------------
    def on_click(self, event):
        # -------------------- Interaction click --------------------
        if not event.inaxes:
            return
        x_click, y_click = event.xdata, event.ydata
        clicked_agent = None
        for (x, y), info in self.node_info.items():
            if np.hypot(x - x_click, y - y_click) < self.circle_radius:
                clicked_agent = info["agent"]
                self.current_target = clicked_agent
                self.current_target_net_id = info["net_id"]
                self.current_target_net_index = info["net_index"]
                break
        self.current_selected_interaction = None
        self.delete_interaction_btn.setVisible(False)
        if clicked_agent:
            self.display_parameters(clicked_agent)
        for (x, y), inter in self.interaction_info.items():
            if np.hypot(x - x_click, y - y_click) < 0.45:
                self.current_selected_interaction = inter
                self.current_target = None
                self.delete_interaction_btn.setVisible(True)
                self.display_interaction_parameters(inter)
                return


    # -------------------- Display agent + interactions --------------------
    def display_parameters(self, agent):
        if self.info_mode != "parameters":
            return
        self.add_interaction_btn.setVisible(True)
        self.current_selected_interaction = None
        self.delete_interaction_btn.setVisible(False)
        self.interaction_links.clear()

        text = f"<b>Agent Parameters:</b><br>"
        text += f"<i>Name:</i> {agent.get_name()}<br>"
        text += f"<i>Location:</i> Network {self.current_target_net_id}, Index {self.current_target_net_index}<br><br>"

        # Add initial value editor slider
        initial_val = self.initial_values.get(agent.get_name(), getattr(agent, 'value', 0.0))
        text += f'<a href="init_value">{initial_val:.2f}</a><br>'

        for key, value in agent.get_params().items():
            text += f'<a href="agent:{key}">{key}</a>: {value}<br>'
        text += "<br>"

        all_interactions = (agent.get_incoming() or []) + (agent.get_outgoing() or [])
        seen = set()
        unique_interactions = []
        for inter in all_interactions:
            if id(inter) not in seen:
                seen.add(id(inter))
                unique_interactions.append(inter)

        for inter in unique_interactions:
            inputs = self._get_interaction_inputs(inter)
            outputs = self._get_interaction_outputs(inter)

            text += "<b>Interaction:</b><br>"

            # Inputs
            text += "&nbsp;&nbsp;<i>Inputs:</i><br>"
            for a in inputs:
                text += f"&nbsp;&nbsp;&nbsp;&nbsp;{a.get_name()}<br>"

            # Outputs
            text += "&nbsp;&nbsp;<i>Outputs:</i><br>"
            for a in outputs:
                text += f"&nbsp;&nbsp;&nbsp;&nbsp;{a.get_name()}<br>"

            # Parameters
            for key, val in inter.get_params().items():
                link_id = f"param:{id(inter)}:{key}"
                self.interaction_links[link_id] = {
                    "type": "param",
                    "interaction": inter,
                    "param": key
                }
                text += f'&nbsp;&nbsp;<a href="{link_id}">{key}</a>: {val}<br>'

            text += "<br>"


        self.agent_info_box.setHtml(text)

    # -------------------- Handle parameter clicks --------------------
    def handle_param_click(self, link):
        link_str = link.toString()
        if link_str == "init_value":
            agent = self.current_target
            values_list = [i/100.0 for i in range(0, 101)]
            current_val = self.initial_values.get(agent.get_name(), getattr(agent, 'value', 0.0))
            def update(name, val):
                self.initial_values[agent.get_name()] = val
                self.sync_simulation()
                self.display_parameters(agent)
            dlg = ParamSliderDialog("Initial Value", current_val, values_list, update)
            dlg.exec_()
            return

        # ---------------- Agent parameter slider ----------------
        if link_str.startswith("agent:"):
            _, param = link_str.split(":", 1)
            agent = self.current_target
            if self.agent_ranges is None or self.agent_ranges[1] is None or param not in self.agent_ranges[1]:
                return
            current_val = agent.get_params().get(param)
            param_range = self.agent_ranges[1][param]
            def update(pname, val):
                params = agent.get_params().copy()
                params[pname] = val
                agent.set_params(params)
                self.sync_simulation()
                self.draw_networks()
                self.display_parameters(agent)
            dlg = ParamSliderDialog(param, current_val, param_range, update)
            dlg.exec_()
            return

        info = self.interaction_links.get(link_str)
        if not info:
            return
        kind = info.get('type')
        inter = info.get('interaction')
        self.current_selected_interaction = inter
        self.delete_interaction_btn.setVisible(True)

        # if kind in ('from', 'to'):
        #     agent_names = []
        #     for net in self._get_networks():
        #         try:
        #             for i in range(net.get_volume()):
        #                 agent_names.append(net.get_agent(i).get_name())
        #         except Exception:
        #             continue

        #     current_name = inter.get_input().get_name() if kind=='from' and inter.get_input() else inter.get_output().get_name() if kind=='to' and inter.get_output() else "?"
        #     def on_change(pname, val):
        #         for info_item in self.node_info.values():
        #             if info_item['agent'].get_name() == val:
        #                 if kind=='from':
        #                     inter.set_input(info_item['agent'])                             
        #                     for interaction in self.scale.interactions:
        #                         if isinstance(interaction, HillGate) and inter in interaction.interactions:
        #                             interaction.set_up(interaction.interactions)
        #                 else: inter.set_output(info_item['agent'])
                        
        #                 self.sync_simulation()
        #                 self.draw_networks()
        #                 print('helloo?')
        #                 self.display_parameters(self.current_target)
        #                 return
        #     dlg = ParamDropdownDialog("From" if kind=='from' else "To", current_name, agent_names, on_change)
        #     dlg.exec_()
        #     return
        
        if kind=='param':
            param = info.get('param')
            current_val = inter.get_params().get(param)
            param_range = inter.get_default_range()[param]

            def update(pname, val):
                params = inter.get_params().copy()
                params[pname] = val
                inter.set_params(params)
                self.sync_simulation()
                self.draw_networks()
                self.display_parameters(self.current_target)
            dlg = ParamSliderDialog(param, current_val, param_range, update)
            dlg.exec_()
            return

    # -------------------- Add/Delete Interaction --------------------
    def add_interaction(self):
        if not self.current_target:
            return
        agent = self.current_target
        net_id = self.current_target_net_id
        network = self.scale.get_network(net_id)

        default_params = {}
        if self.interaction_ranges and len(self.interaction_ranges) > 2 and self.interaction_ranges[2]:
            for p, vals in self.interaction_ranges[2].items():
                default_params[p] = vals[0] if isinstance(vals, (list, tuple)) else vals
        new_inter = Hill(agent, agent, params=default_params)
        network.add_interaction(new_inter)
        new_inter.set_input(agent)
        new_inter.set_output(agent)

        self.sync_simulation()
        self.draw_networks()
        self.display_parameters(agent)

    def delete_interaction(self):
        inter = getattr(self, 'current_selected_interaction', None)
        if not inter:
            return
        
        self.scale.remove_interaction(inter)

        self.current_selected_interaction = None
        self.delete_interaction_btn.setVisible(False)
        
        self.sync_simulation()
        self.draw_networks()
        if self.current_target:
            self.display_parameters(self.current_target)

    # -------------------- Run Simulation --------------------
    def run_simulation(self):
        if self.simulation:
            self.simulation.run_sim()







# Display.py
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class Display(QMainWindow):
    def __init__(self, simulation, y0=None, t_range=None):
        """
        simulation: a Simulation instance containing model -> scale -> networks
        y0: initial state for simulation
        t_range: time points for simulation
        """
        super().__init__()
        self.setWindowTitle("Network Display")
        self.setGeometry(100, 100, 1200, 800)

        if not hasattr(simulation, "run_sim") or not hasattr(simulation, "model"):
            raise ValueError("Expected a Simulation instance with a .model attribute")
        
        self.simulation = simulation
        self.y0 = y0
        self.t_range = t_range
        self.scale = getattr(simulation.model, "system", None) or (simulation.model.scales[0] if getattr(simulation.model, "scales", None) else None)
        if self.scale is None:
            raise ValueError("Simulation's model has no system or scales")

        # Arrow styles for interactions
        self.arrow_styles = {
            "inhibitory": {"color": "red", "linestyle": "dashed", "arrowstyle": "-|>"},
            "sufficient": {"color": "green", "linestyle": "solid", "arrowstyle": "->"},
            "necessary": {"color": "blue", "linestyle": "dotted", "arrowstyle": "->"},
        }

        # Network display
        self.display_widget = NetworkDisplay(self.simulation, self.arrow_styles)

        # Layout
        central_widget = QWidget()
        layout = QVBoxLayout(central_widget)
        layout.addWidget(self.display_widget)

        # Run simulation button
        self.run_button = QPushButton("▶ Run Simulation")
        self.run_button.clicked.connect(self.run_simulation)
        layout.addWidget(self.run_button)

        self.setCentralWidget(central_widget)

    def run_simulation(self):
        """Run the simulation and plot results in an embedded matplotlib canvas."""
        if not self.simulation:
            print("⚠️ No simulation configured.")
            return
        # try:
            # Run simulation
        if self.y0 is not None or self.t_range is not None:
            self.simulation.y0 = self.y0
            self.simulation.t_range = self.t_range
        self.simulation.run_sim()

        t = self.simulation.get_time()
        y = self.simulation.get_results()
        # except Exception as e:
        #     print(f"Error during simulation: {e}")
        # return

        # Embed plot in GUI
        if not hasattr(self, "sim_canvas"):
            self.sim_figure = Figure(figsize=(6, 4))
            self.sim_canvas = FigureCanvas(self.sim_figure)
            self.sim_ax = self.sim_figure.add_subplot(111)
            self.centralWidget().layout().addWidget(self.sim_canvas)
        else:
            self.sim_ax.clear()

        # Get agent names and initial values
        agents = self.simulation.model.system.get_agents()
        agent_names = [agent.get_name() for agent in agents]
        y0_vals = self.simulation.y0
        if hasattr(y0_vals, "__len__") and len(y0_vals) == len(agent_names):
            legend_labels = [f"{name} (init={val:.2f})" for name, val in zip(agent_names, y0_vals)]
        else:
            legend_labels = agent_names

        # Plot
        if y.ndim == 1:
            label = legend_labels[0] if legend_labels else "var0"
            self.sim_ax.plot(t, y, label=label)
        elif y.ndim == 2:
            for i in range(len(y[0])):
                label = legend_labels[i] if i < len(legend_labels) else f"var{i}"
                self.sim_ax.plot(t, y[:, i], label=label)
        else:
            self.sim_ax.text(0.5, 0.5, "Unsupported data shape", ha="center", va="center")

        self.sim_ax.set_xlabel("t")
        self.sim_ax.set_ylabel("value")
        self.sim_ax.legend()
        self.sim_canvas.draw()

        if not hasattr(self, "heuristics_btn"):
            self.heuristics_btn = QPushButton("📊 Show Heuristics")
            self.heuristics_btn.clicked.connect(self.show_heuristics)
            self.centralWidget().layout().addWidget(self.heuristics_btn)
    
    def show_heuristics(self):
        self.display_widget.show_heuristics_from_simulation()



def run_display_app(simulation, y0=None, t_range=None):
    app = QApplication(sys.argv)
    win = Display(simulation, y0=y0, t_range=t_range)
    win.show()
    sys.exit(app.exec_())
