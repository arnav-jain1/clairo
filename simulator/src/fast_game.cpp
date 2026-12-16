#include "cppanatron/fast_game.hpp"

#include <cstring>
#include <limits>
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

using catan::Edges;
using catan::Nodes;

constexpr int kNodes = 54;
constexpr int kEdges = 72;
constexpr int kTiles = 19;
constexpr std::array<int, 5> kDevTotals{14, 2, 2, 2, 5};  // cppanatron order
// cppanatron card order (knight, yop, monopoly, road building, vp) -> fast order
// (knight, vp, road building, yop, monopoly)
constexpr std::array<int, 5> kToFastCard{0, 3, 4, 2, 1};

int pips(int number) { return 6 - std::abs(7 - number); }
int pop(Nodes m) { return std::popcount(m); }
int pop(Edges m) {
    return std::popcount(static_cast<std::uint64_t>(m)) +
           std::popcount(static_cast<std::uint64_t>(m >> 64));
}

std::pair<int, int> port_nodes(const Tile& tile) {
    switch (*tile.port_direction) {
        case Direction::west: return {tile.nodes[5], tile.nodes[4]};
        case Direction::northwest: return {tile.nodes[0], tile.nodes[5]};
        case Direction::northeast: return {tile.nodes[1], tile.nodes[0]};
        case Direction::east: return {tile.nodes[2], tile.nodes[1]};
        case Direction::southeast: return {tile.nodes[3], tile.nodes[2]};
        case Direction::southwest: return {tile.nodes[4], tile.nodes[3]};
    }
    return {-1, -1};
}

Nodes buildings(const catan::Player& p) { return p.settlements | p.cities; }

}  // namespace

// ---------------------------------------------------------------- layout

const FastLayout& FastLayout::get() {
    static const FastLayout layout;
    return layout;
}

FastLayout::FastLayout() {
    const catan::Topology& t = catan::topology();
    const CatanMap map = CatanMap::build(MapType::base, 0);
    const GraphTopology ours = graph_topology(map);
    if (static_cast<int>(ours.tiles.size()) != kTiles || static_cast<int>(ours.edges.size()) != kEdges ||
        ours.num_nodes != kNodes) {
        throw std::logic_error("unexpected base map shape");
    }
    std::array<std::set<int>, kNodes> adj_a, adj_b;
    for (const Edge& e : ours.edges) {
        adj_a[static_cast<std::size_t>(e.a)].insert(e.b);
        adj_a[static_cast<std::size_t>(e.b)].insert(e.a);
    }
    for (int e = 0; e < kEdges; ++e) {
        const int a = t.edge_nodes[e][0], b = t.edge_nodes[e][1];
        adj_b[static_cast<std::size_t>(a)].insert(b);
        adj_b[static_cast<std::size_t>(b)].insert(a);
    }
    std::set<std::set<int>> fast_tiles;
    for (int i = 0; i < kTiles; ++i) {
        fast_tiles.insert(std::set<int>(t.tile_nodes[i], t.tile_nodes[i] + 6));
    }
    // Our ports: the two nodes of each port tile, in map order.
    std::vector<std::pair<int, int>> our_ports;
    for (const Tile& tile : map.tiles()) {
        if (tile.kind == TileKind::port && tile.port_direction.has_value()) {
            our_ports.push_back(port_nodes(tile));
        }
    }
    // Breadth-first order of our nodes, then backtracking over adjacency-preserving maps.
    std::vector<int> order{0};
    std::vector<bool> seen(kNodes, false);
    seen[0] = true;
    for (std::size_t k = 0; k < order.size(); ++k) {
        for (int u : adj_a[static_cast<std::size_t>(order[k])]) {
            if (!seen[static_cast<std::size_t>(u)]) {
                seen[static_cast<std::size_t>(u)] = true;
                order.push_back(u);
            }
        }
    }
    std::array<int, kNodes> m{};
    m.fill(-1);
    std::vector<bool> used(kNodes, false);
    bool found = false;
    auto accept = [&]() {
        for (const auto& nodes : ours.tile_nodes) {
            std::set<int> image;
            for (int n : nodes) image.insert(m[static_cast<std::size_t>(n)]);
            if (!fast_tiles.contains(image)) return false;
        }
        for (int alt = 0; alt < 2; ++alt) {
            std::set<std::set<int>> fast_ports;
            for (int i = 0; i < 9; ++i) fast_ports.insert({t.port_nodes[alt][i][0], t.port_nodes[alt][i][1]});
            std::set<std::set<int>> mapped;
            for (const auto& [a, b] : our_ports) mapped.insert({m[static_cast<std::size_t>(a)], m[static_cast<std::size_t>(b)]});
            if (mapped == fast_ports) {
                alternate_ports = alt == 1;
                return true;
            }
        }
        return false;
    };
    std::function<void(std::size_t)> go = [&](std::size_t i) {
        if (found) return;
        if (i == order.size()) {
            found = accept();
            return;
        }
        const int v = order[i];
        std::vector<int> anchors;
        for (int u : adj_a[static_cast<std::size_t>(v)]) {
            if (m[static_cast<std::size_t>(u)] >= 0) anchors.push_back(m[static_cast<std::size_t>(u)]);
        }
        for (int c = 0; c < kNodes && !found; ++c) {
            if (used[static_cast<std::size_t>(c)] || adj_b[static_cast<std::size_t>(c)].size() != adj_a[static_cast<std::size_t>(v)].size()) continue;
            bool ok = true;
            for (int a : anchors) ok = ok && adj_b[static_cast<std::size_t>(a)].contains(c);
            if (!ok) continue;
            m[static_cast<std::size_t>(v)] = c;
            used[static_cast<std::size_t>(c)] = true;
            go(i + 1);
            if (found) return;
            used[static_cast<std::size_t>(c)] = false;
            m[static_cast<std::size_t>(v)] = -1;
        }
    };
    go(0);
    if (!found) {
        throw std::logic_error("the fast engine's board does not line up with the base map");
    }
    for (int n = 0; n < kNodes; ++n) {
        node_to_fast[static_cast<std::size_t>(n)] = m[static_cast<std::size_t>(n)];
        node_from_fast[static_cast<std::size_t>(m[static_cast<std::size_t>(n)])] = n;
    }
    for (int e = 0; e < kEdges; ++e) {
        const Edge& ours_edge = ours.edges[static_cast<std::size_t>(e)];
        const int a = m[static_cast<std::size_t>(ours_edge.a)], b = m[static_cast<std::size_t>(ours_edge.b)];
        for (int f = 0; f < kEdges; ++f) {
            if ((t.edge_nodes[f][0] == a && t.edge_nodes[f][1] == b) ||
                (t.edge_nodes[f][0] == b && t.edge_nodes[f][1] == a)) {
                edge_to_fast[static_cast<std::size_t>(e)] = f;
                edge_from_fast[static_cast<std::size_t>(f)] = e;
            }
        }
    }
    for (int i = 0; i < kTiles; ++i) {
        std::set<int> image;
        for (int n : ours.tile_nodes[static_cast<std::size_t>(i)]) image.insert(m[static_cast<std::size_t>(n)]);
        for (int f = 0; f < kTiles; ++f) {
            if (std::set<int>(t.tile_nodes[f], t.tile_nodes[f] + 6) == image) {
                tile_to_fast[static_cast<std::size_t>(i)] = f;
                tile_from_fast[static_cast<std::size_t>(f)] = i;
            }
        }
        tile_coordinate[static_cast<std::size_t>(i)] = ours.tiles[static_cast<std::size_t>(i)];
    }
    const int alt = alternate_ports ? 1 : 0;
    for (std::size_t k = 0; k < our_ports.size(); ++k) {
        const std::set<int> mapped{m[static_cast<std::size_t>(our_ports[k].first)], m[static_cast<std::size_t>(our_ports[k].second)]};
        for (int i = 0; i < 9; ++i) {
            if (std::set<int>{t.port_nodes[alt][i][0], t.port_nodes[alt][i][1]} == mapped) {
                port_slot[k] = i;
                port_pair[static_cast<std::size_t>(i)] = {our_ports[k].first, our_ports[k].second};
            }
        }
    }

    // The flat action table.
    const FlatActionSpace space(2, MapType::base);
    flat_size = space.size();
    flat.resize(flat_size);
    plain_to_flat.fill(-1);
    for (auto& row : robber_to_flat) row.fill(-1);
    for (auto& a : trade_to_flat) for (auto& b : a) b.fill(-1);
    std::map<Coordinate, int> tile_row;
    for (int i = 0; i < kTiles; ++i) tile_row[ours.tiles[static_cast<std::size_t>(i)]] = i;
    std::map<std::pair<int, int>, int> edge_row;
    for (int e = 0; e < kEdges; ++e) {
        const Edge n = ours.edges[static_cast<std::size_t>(e)].normalized();
        edge_row[{n.a, n.b}] = e;
    }
    for (std::size_t i = 0; i < flat_size; ++i) {
        const Action& a = space.at(i);
        Flat f;
        switch (a.type) {
            case ActionType::roll: f.fast = catan::ROLL_DICE; break;
            case ActionType::end_turn: f.fast = catan::END_TURN; break;
            case ActionType::buy_development_card: f.fast = catan::BUY_DEV; break;
            case ActionType::play_knight_card: f.fast = catan::PLAY_KNIGHT; break;
            case ActionType::play_road_building: f.fast = catan::PLAY_ROAD_BUILDING; break;
            case ActionType::build_settlement:
                f.fast = node_to_fast[static_cast<std::size_t>(std::get<int>(a.value))];
                break;
            case ActionType::build_city:
                f.fast = 126 + node_to_fast[static_cast<std::size_t>(std::get<int>(a.value))];
                break;
            case ActionType::build_road: {
                const Edge n = std::get<Edge>(a.value).normalized();
                f.fast = 54 + edge_to_fast[static_cast<std::size_t>(edge_row.at({n.a, n.b}))];
                break;
            }
            case ActionType::discard_resource:
                f.fast = catan::DISCARD_ONE + static_cast<int>(std::get<Resource>(a.value));
                break;
            case ActionType::play_monopoly:
                f.fast = catan::MONOPOLY + static_cast<int>(std::get<Resource>(a.value));
                break;
            case ActionType::play_year_of_plenty: {
                const auto& cards = std::get<std::vector<Resource>>(a.value);
                if (cards.size() != 2) {
                    f.kind = 3;
                    break;
                }
                int x = static_cast<int>(cards[0]), y = static_cast<int>(cards[1]);
                if (x > y) std::swap(x, y);
                int k = 0;
                for (int p = 0; p < 5; ++p) {
                    for (int q = p; q < 5; ++q, ++k) {
                        if (p == x && q == y) f.fast = catan::YEAR_OF_PLENTY + k;
                    }
                }
                break;
            }
            case ActionType::move_robber: {
                const auto& move = std::get<FlatRobberMove>(a.value);
                f.kind = 1;
                f.fast = tile_to_fast[static_cast<std::size_t>(tile_row.at(move.coordinate))];
                f.victim = move.victim_slot.has_value();
                robber_to_flat[static_cast<std::size_t>(f.fast)][f.victim ? 1 : 0] = static_cast<int>(i);
                break;
            }
            case ActionType::maritime_trade: {
                const auto& trade = std::get<MaritimeTrade>(a.value);
                f.kind = 2;
                f.fast = static_cast<int>(*trade.cards[0]);
                f.receive = static_cast<int>(*trade.cards[4]);
                f.rate = 0;
                for (int k = 0; k < 4; ++k) f.rate += trade.cards[static_cast<std::size_t>(k)].has_value() ? 1 : 0;
                trade_to_flat[static_cast<std::size_t>(f.fast)][static_cast<std::size_t>(f.receive)][static_cast<std::size_t>(f.rate)] = static_cast<int>(i);
                break;
            }
            default:
                throw std::logic_error("unexpected action in the flat table");
        }
        if (f.kind == 0) plain_to_flat[static_cast<std::size_t>(f.fast)] = static_cast<int>(i);
        flat[i] = f;
    }
}

// ---------------------------------------------------------------- game

FastGame::FastGame(std::uint64_t seed, FastRules rules) : rules_(rules) {
    init(CatanMap::build(MapType::base, seed, NumberPlacement::spiral_random_corner), seed);
}

FastGame::FastGame(const CatanMap& map, std::uint64_t seed, FastRules rules) : rules_(rules) {
    init(map, seed);
}

FastGame::FastGame(const Game& game, std::uint64_t seed)
    : rules_{game.victory_points_to_win(), game.discard_limit(), 400} {
    if (game.colors().size() != 2) throw std::invalid_argument("FastGame copies two-player games");
    init(game.board().map(), seed);
    const FastLayout& L = FastLayout::get();
    catan::State& s = state_;
    const auto& colors = game.colors();
    // Pieces, hands and cards.
    std::map<std::pair<int, int>, int> edge_row;
    const auto& land_edges = game.board().map().land_edges();
    for (std::size_t e = 0; e < land_edges.size(); ++e) {
        const Edge n = land_edges[e].normalized();
        edge_row[{n.a, n.b}] = static_cast<int>(e);
    }
    for (int i = 0; i < 2; ++i) {
        const PlayerState& p = game.players()[static_cast<std::size_t>(i)];
        catan::Player& q = s.p[i];
        q = catan::Player{};
        for (int r = 0; r < 5; ++r) q.hand[r] = static_cast<std::uint8_t>(p.resources[static_cast<std::size_t>(r)]);
        for (int c = 0; c < 5; ++c) {
            const int k = kToFastCard[static_cast<std::size_t>(c)];
            q.dev[k] = static_cast<std::uint8_t>(p.development_cards[static_cast<std::size_t>(c)]);
            q.played[k] = static_cast<std::uint8_t>(p.played_development_cards[static_cast<std::size_t>(c)]);
            if (c < 4) {
                owned_at_start_[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)] =
                    p.development_card_owned_at_start[static_cast<std::size_t>(c)];
                // the fast engine plays a card when it holds more than it bought this turn
                q.bought[k] = p.development_card_owned_at_start[static_cast<std::size_t>(c)] ? 0 : q.dev[k];
            }
        }
        q.played_dev = p.has_played_development_card_in_turn;
        for (int node : p.settlements) q.settlements |= Nodes(1) << L.node_to_fast[static_cast<std::size_t>(node)];
        for (int node : p.cities) q.cities |= Nodes(1) << L.node_to_fast[static_cast<std::size_t>(node)];
        for (const Edge& e : p.roads) {
            const Edge n = e.normalized();
            q.roads |= Edges(1) << L.edge_to_fast[static_cast<std::size_t>(edge_row.at({n.a, n.b}))];
        }
        const auto ports = game.board().player_port_resources(colors[static_cast<std::size_t>(i)]);
        const bool generic = ports.contains(std::nullopt);
        for (int r = 0; r < 5; ++r) {
            q.ratio[r] = static_cast<std::uint8_t>(ports.contains(static_cast<Resource>(r)) ? 2 : (generic ? 3 : 4));
        }
        s.road_len[i] = static_cast<std::uint8_t>(p.longest_road_length);
        if (p.has_road) s.longest_road = static_cast<std::int8_t>(i);
        if (p.has_army) s.largest_army = static_cast<std::int8_t>(i);
        last_bought_[static_cast<std::size_t>(i)] = p.last_development_card_bought_completed_turn;
    }
    for (int r = 0; r < 5; ++r) s.bank[r] = static_cast<std::uint8_t>(game.resource_bank()[static_cast<std::size_t>(r)]);
    std::fill(s.deck, s.deck + 5, std::uint8_t{0});
    for (DevelopmentCard card : game.development_deck()) ++s.deck[kToFastCard[static_cast<std::size_t>(card)]];
    // Board and turn.
    std::map<Coordinate, int> tile_row;
    for (int i = 0; i < kTiles; ++i) tile_row[L.tile_coordinate[static_cast<std::size_t>(i)]] = i;
    s.robber = static_cast<std::uint8_t>(L.tile_to_fast[static_cast<std::size_t>(tile_row.at(game.board().robber_coordinate()))]);
    s.cur = static_cast<std::uint8_t>(game.current_player_index());
    s.turn_player = static_cast<std::uint8_t>(game.current_turn_index());
    num_turns_ = game.num_turns();
    completed_turns_ = game.completed_turns();
    s.turn = static_cast<std::uint32_t>(completed_turns_);
    s.steps = 0;
    s.winner = -1;
    int placed = 0;
    for (const PlayerState& p : game.players()) placed += static_cast<int>(p.settlements.size() + p.cities.size());
    const PlayerState& mover = game.players()[static_cast<std::size_t>(game.current_player_index())];
    const PlayerState& turn = game.players()[static_cast<std::size_t>(game.current_turn_index())];
    s.discard_count = 0;
    s.free_roads = 0;
    s.last_setup_node = -1;
    if (game.is_initial_build_phase()) {
        s.setup_count = static_cast<std::uint8_t>(placed);
        s.pre_roll = false;
        if (game.current_prompt() == ActionPrompt::build_initial_road) {
            s.phase = catan::PLACE_ROAD;
            s.last_setup_node = static_cast<std::int8_t>(L.node_to_fast[static_cast<std::size_t>(mover.settlements.back())]);
        } else {
            s.phase = catan::PLACE_SETTLEMENT;
        }
    } else {
        s.setup_count = 4;
        s.pre_roll = !turn.has_rolled;
        if (game.current_prompt() == ActionPrompt::discard) {
            s.phase = catan::DISCARD;
            for (int i = 0; i < 2; ++i) {
                const int owed = game.remaining_discards(colors[static_cast<std::size_t>(i)]);
                if (owed > 0) s.discards[s.discard_count++] = {static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(owed)};
            }
        } else if (game.current_prompt() == ActionPrompt::move_robber) {
            s.phase = catan::MOVE_ROBBER;
        } else if (game.is_road_building()) {
            s.phase = catan::ROAD_BUILDING;
            s.free_roads = static_cast<std::uint8_t>(game.free_roads());
        } else if (!turn.has_rolled) {
            s.phase = catan::PRE_ROLL;
        } else {
            s.phase = catan::MAIN;
        }
    }
    // Balanced Dice.
    const BalancedDice& dice = game.dice_deck();
    catan::Dice& d = s.dice;
    for (int i = 0; i < 11; ++i) d.deck[i] = dice.left()[static_cast<std::size_t>(i)];
    d.recent_len = static_cast<std::uint8_t>(dice.recent_size());
    for (int i = 0; i < dice.recent_size(); ++i) d.recent[i] = dice.recent()[static_cast<std::size_t>(i)];
    s.last_roll = d.recent_len > 0 ? d.recent[d.recent_len - 1] : 0;
    d.total_sevens[0] = static_cast<std::uint16_t>(dice.sevens()[0]);
    d.total_sevens[1] = static_cast<std::uint16_t>(dice.sevens()[1]);
    d.streak_player = static_cast<std::int8_t>(dice.streak_player());
    d.streak_count = static_cast<std::uint16_t>(dice.streak_length());
    if (game.winning_color().has_value()) {
        s.winner = static_cast<std::int8_t>(*game.winning_color() == colors[0] ? 0 : 1);
        s.phase = catan::GAME_OVER;
    }
}

void FastGame::init(const CatanMap& map, std::uint64_t seed) {
    const FastLayout& L = FastLayout::get();
    config_.victory_points = static_cast<std::uint8_t>(rules_.victory_points_to_win);
    config_.discard_threshold = static_cast<std::uint8_t>(rules_.discard_limit);
    config_.friendly_robber_points = 3;
    config_.balanced_dice = true;
    config_.max_steps = 0xFFFFFFFFu;
    random_ = catan::Rng(seed * 0x9E3779B97F4A7C15ULL + 12345);
    std::int8_t resources[kTiles];
    std::uint8_t numbers[kTiles];
    std::int8_t ports[9];
    std::map<Coordinate, int> row;
    for (int i = 0; i < kTiles; ++i) row[L.tile_coordinate[static_cast<std::size_t>(i)]] = i;
    for (const auto& [coordinate, index] : map.coordinate_to_tile()) {
        const Tile& tile = map.tiles().at(static_cast<std::size_t>(index));
        if (tile.kind != TileKind::land) continue;
        const int r = row.at(coordinate);
        const int f = L.tile_to_fast[static_cast<std::size_t>(r)];
        tile_resource_[static_cast<std::size_t>(r)] = tile.resource.has_value() ? static_cast<int>(*tile.resource) : -1;
        tile_number_[static_cast<std::size_t>(r)] = tile.number.value_or(0);
        resources[f] = static_cast<std::int8_t>(tile_resource_[static_cast<std::size_t>(r)]);
        numbers[f] = static_cast<std::uint8_t>(tile_number_[static_cast<std::size_t>(r)]);
    }
    node_port_.fill(-1);
    std::size_t k = 0;
    for (const Tile& tile : map.tiles()) {
        if (tile.kind != TileKind::port || !tile.port_direction.has_value()) continue;
        const int slot = L.port_slot[k++];
        ports[slot] = tile.resource.has_value() ? static_cast<std::int8_t>(*tile.resource) : std::int8_t{-1};
        const auto [a, b] = port_nodes(tile);
        const int kind = tile.resource.has_value() ? 1 + static_cast<int>(*tile.resource) : 0;
        node_port_[static_cast<std::size_t>(a)] = kind;
        node_port_[static_cast<std::size_t>(b)] = kind;
    }
    board_ = catan::Board::from_layout(resources, numbers, ports, L.alternate_ports);
    state_ = catan::initial(board_);
}

int FastGame::legal(std::uint8_t out[catan::ACTIONS]) const {
    if (over()) return 0;
    return catan::legal_actions(board_, state_, config_, out);
}

int FastGame::flat_index(int id) const {
    const FastLayout& L = FastLayout::get();
    if (id >= catan::MOVE_ROBBER_TO && id < catan::DISCARD_ONE) {
        const int tile = id - catan::MOVE_ROBBER_TO;
        const catan::Player& other = state_.p[1 - state_.cur];
        const bool victim = (buildings(other) & catan::topology().tile_mask[tile]) != 0 &&
                            std::accumulate(other.hand, other.hand + 5, 0) > 0;
        return L.robber_to_flat[static_cast<std::size_t>(tile)][victim ? 1 : 0];
    }
    if (id >= catan::TRADE) {
        const int give = (id - catan::TRADE) / 4;
        int receive = (id - catan::TRADE) % 4;
        receive += receive >= give ? 1 : 0;
        const int rate = state_.p[state_.cur].ratio[give];
        return L.trade_to_flat[static_cast<std::size_t>(give)][static_cast<std::size_t>(receive)][static_cast<std::size_t>(rate)];
    }
    return L.plain_to_flat[static_cast<std::size_t>(id)];
}

int FastGame::fast_id(int flat_index) const {
    const FastLayout::Flat& f = FastLayout::get().flat.at(static_cast<std::size_t>(flat_index));
    switch (f.kind) {
        case 0: return f.fast;
        case 1: return catan::MOVE_ROBBER_TO + f.fast;
        case 2: return catan::TRADE + f.fast * 4 + (f.receive < f.fast ? f.receive : f.receive - 1);
        default: throw std::invalid_argument("that action is not in the fast engine (single-card Year of Plenty)");
    }
}

void FastGame::after_act(int id, catan::Phase before, int before_setup) {
    if (before == catan::PLACE_ROAD && (before_setup == 1 || before_setup == 3)) {
        ++num_turns_;  // cppanatron advances the turn twice during a two-player setup
    }
    if (id == catan::END_TURN && before == catan::MAIN) {
        const int who = 1 - state_.turn_player;  // the turn has already passed
        const catan::Player& p = state_.p[who];
        for (int c = 0; c < 4; ++c) {
            owned_at_start_[static_cast<std::size_t>(who)][static_cast<std::size_t>(c)] =
                p.dev[kToFastCard[static_cast<std::size_t>(c)]] > 0;
        }
        ++completed_turns_;
        ++num_turns_;
    }
}

void FastGame::act(int id) {
    const catan::Phase before = state_.phase;
    const int setup = state_.setup_count;
    catan::apply_action(board_, state_, config_, id);
    after_act(id, before, setup);
}

void FastGame::resolve(int outcome) {
    if (state_.phase == catan::DEV_DRAW) {
        last_bought_[state_.cur] = completed_turns_;
    }
    catan::apply_chance(board_, state_, config_, outcome);
}

void FastGame::resolve_random() { resolve(catan::sample_chance(state_, config_, random_)); }

int FastGame::resolve_random_outcome() {
    const int outcome = catan::sample_chance(state_, config_, random_);
    resolve(outcome);
    return outcome;
}

void FastGame::advance() {
    std::uint8_t legal_ids[catan::ACTIONS];
    while (!over()) {
        if (catan::is_chance(state_)) {
            resolve_random();
            continue;
        }
        if (catan::legal_actions(board_, state_, config_, legal_ids) != 1) break;
        act(legal_ids[0]);
    }
}

void FastGame::step_flat(int flat_index) {
    act(fast_id(flat_index));
    advance();
}

std::array<double, 11> FastGame::roll_odds(int seat) const {
    std::uint32_t w[11];
    state_.dice.weights(seat, w);
    double total = 0;
    for (std::uint32_t x : w) total += x;
    std::array<double, 11> out{};
    for (int i = 0; i < 11; ++i) out[static_cast<std::size_t>(i)] = total > 0 ? w[i] / total : catan::DICE_DECK[i] / 36.0;
    return out;
}

std::array<int, 5> FastGame::development_cards(int seat) const {
    std::array<int, 5> out{};
    for (int c = 0; c < 5; ++c) out[static_cast<std::size_t>(c)] = state_.p[seat].dev[kToFastCard[static_cast<std::size_t>(c)]];
    return out;
}

std::array<int, 5> FastGame::played_development_cards(int seat) const {
    std::array<int, 5> out{};
    for (int c = 0; c < 5; ++c) out[static_cast<std::size_t>(c)] = state_.p[seat].played[kToFastCard[static_cast<std::size_t>(c)]];
    return out;
}

std::array<int, 5> FastGame::development_deck() const {
    std::array<int, 5> out{};
    for (int c = 0; c < 5; ++c) out[static_cast<std::size_t>(c)] = state_.deck[kToFastCard[static_cast<std::size_t>(c)]];
    return out;
}

void FastGame::set_development_cards(int seat, const std::array<int, 5>& cards) {
    catan::Player& p = state_.p[seat];
    int pool[5];
    for (int k = 0; k < 5; ++k) pool[k] = state_.deck[k] + p.dev[k];
    for (int c = 0; c < 5; ++c) {
        const int k = kToFastCard[static_cast<std::size_t>(c)];
        if (cards[static_cast<std::size_t>(c)] > pool[k]) throw std::invalid_argument("not enough cards of that kind unseen");
    }
    for (int c = 0; c < 5; ++c) {
        const int k = kToFastCard[static_cast<std::size_t>(c)];
        const int n = cards[static_cast<std::size_t>(c)];
        p.dev[k] = static_cast<std::uint8_t>(n);
        state_.deck[k] = static_cast<std::uint8_t>(pool[k] - n);
        p.bought[k] = static_cast<std::uint8_t>(std::min<int>(p.bought[k], n));
        if (c < 4) {
            owned_at_start_[static_cast<std::size_t>(seat)][static_cast<std::size_t>(c)] = p.dev[k] > p.bought[k];
        }
    }
}

void FastGame::encode(int seat, float* tiles, float* nodes, float* edges, float* players, float* global,
                      std::uint8_t* mask, int version) const {
    if (version == 4) {
        // The third format copied to the front of the wider hex, vertex and player rows, then the Balanced Dice extras.
        std::array<float, kTiles * GraphObsSpec3::kTileFeatures> t3;
        std::array<float, kNodes * GraphObsSpec3::kNodeFeatures> n3;
        std::array<float, 2 * GraphObsSpec3::kPlayerFeatures> p3;
        encode(seat, t3.data(), n3.data(), edges, p3.data(), global, mask, 3);
        const auto lengthen = [](const float* from, int rows, int narrow, int wide, float* to) {
            for (int r = 0; r < rows; ++r) {
                std::copy_n(from + r * narrow, narrow, to + r * wide);
                std::fill(to + r * wide + narrow, to + (r + 1) * wide, 0.0f);
            }
        };
        lengthen(t3.data(), kTiles, GraphObsSpec3::kTileFeatures, GraphObsSpec4::kTileFeatures, tiles);
        lengthen(n3.data(), kNodes, GraphObsSpec3::kNodeFeatures, GraphObsSpec4::kNodeFeatures, nodes);
        lengthen(p3.data(), 2, GraphObsSpec3::kPlayerFeatures, GraphObsSpec4::kPlayerFeatures, players);
        encode_extras4(seat, tiles, nodes, players);
        return;
    }
    if (version == 3) {
        // The second format, with its vertex, player and global rows copied to the front of the longer rows, then the extras.
        std::array<float, kNodes * GraphObsSpec2::kNodeFeatures> n2;
        std::array<float, 2 * GraphObsSpec2::kPlayerFeatures> p2;
        std::array<float, GraphObsSpec2::kGlobalFeatures> g2;
        encode(seat, tiles, n2.data(), edges, p2.data(), g2.data(), mask, 2);
        const auto lengthen = [](const float* from, int rows, int narrow, int wide, float* to) {
            for (int r = 0; r < rows; ++r) {
                std::copy_n(from + r * narrow, narrow, to + r * wide);
                std::fill(to + r * wide + narrow, to + (r + 1) * wide, 0.0f);
            }
        };
        lengthen(n2.data(), kNodes, GraphObsSpec2::kNodeFeatures, GraphObsSpec3::kNodeFeatures, nodes);
        lengthen(p2.data(), 2, GraphObsSpec2::kPlayerFeatures, GraphObsSpec3::kPlayerFeatures, players);
        lengthen(g2.data(), 1, GraphObsSpec2::kGlobalFeatures, GraphObsSpec3::kGlobalFeatures, global);
        encode_extras3(seat, nodes, edges, players, global);
        return;
    }
    if (version == 2) {
        // The first format into scratch rows, copied to the front of the wider rows, then the extras.
        std::array<float, kTiles * GraphObsSpec::kTileFeatures> t1;
        std::array<float, kNodes * GraphObsSpec::kNodeFeatures> n1;
        std::array<float, kEdges * GraphObsSpec::kEdgeFeatures> e1;
        std::array<float, 2 * GraphObsSpec::kPlayerFeatures> p1;
        std::array<float, GraphObsSpec::kGlobalFeatures> g1;
        encode(seat, t1.data(), n1.data(), e1.data(), p1.data(), g1.data(), mask, 1);
        const auto widen = [](const float* from, int rows, int narrow, int wide, float* to) {
            for (int r = 0; r < rows; ++r) {
                std::copy_n(from + r * narrow, narrow, to + r * wide);
                std::fill(to + r * wide + narrow, to + (r + 1) * wide, 0.0f);
            }
        };
        widen(t1.data(), kTiles, GraphObsSpec::kTileFeatures, GraphObsSpec2::kTileFeatures, tiles);
        widen(n1.data(), kNodes, GraphObsSpec::kNodeFeatures, GraphObsSpec2::kNodeFeatures, nodes);
        widen(e1.data(), kEdges, GraphObsSpec::kEdgeFeatures, GraphObsSpec2::kEdgeFeatures, edges);
        widen(p1.data(), 2, GraphObsSpec::kPlayerFeatures, GraphObsSpec2::kPlayerFeatures, players);
        widen(g1.data(), 1, GraphObsSpec::kGlobalFeatures, GraphObsSpec2::kGlobalFeatures, global);
        encode_extras(seat, tiles, nodes, edges, players, global);
        return;
    }
    const FastLayout& L = FastLayout::get();
    const catan::Topology& t = catan::topology();
    const catan::State& s = state_;
    const int me = seat, opp = 1 - seat;
    const std::array<int, 2> seats{me, opp};
    const int target = rules_.victory_points_to_win;
    std::fill(tiles, tiles + kTiles * GraphObsSpec::kTileFeatures, 0.0f);
    std::fill(nodes, nodes + kNodes * GraphObsSpec::kNodeFeatures, 0.0f);
    std::fill(edges, edges + kEdges * GraphObsSpec::kEdgeFeatures, 0.0f);
    std::fill(players, players + 2 * GraphObsSpec::kPlayerFeatures, 0.0f);
    std::fill(global, global + GraphObsSpec::kGlobalFeatures, 0.0f);

    const bool initial = s.phase == catan::PLACE_SETTLEMENT || s.phase == catan::PLACE_ROAD;
    const bool rolled = !initial && !s.pre_roll;  // the turn player's has_rolled
    const int roller = rolled ? 1 - s.turn_player : s.turn_player;
    const auto roller_odds = roll_odds(roller);
    const int robber_row = L.tile_from_fast[s.robber];

    // Hexes, and each node's producing hexes.
    std::array<std::array<float, 5>, kNodes> node_pips{};
    std::array<std::array<float, 5>, kNodes> node_rate{};  // per-roll production, robber excluded
    for (int r = 0; r < kTiles; ++r) {
        float* row = tiles + r * GraphObsSpec::kTileFeatures;
        const int res = tile_resource_[static_cast<std::size_t>(r)];
        const int n = tile_number_[static_cast<std::size_t>(r)];
        if (res >= 0) row[res] = 1.0f; else row[5] = 1.0f;
        const bool robbed = r == robber_row;
        if (n > 0) {
            row[6] = n / 12.0f;
            row[7] = pips(n) / 5.0f;
            row[9] = static_cast<float>(roller_odds[static_cast<std::size_t>(n - 2)]) * 5.0f;
            const int f = L.tile_to_fast[static_cast<std::size_t>(r)];
            for (int k = 0; k < 6; ++k) {
                const int node = L.node_from_fast[t.tile_nodes[f][k]];
                node_pips[static_cast<std::size_t>(node)][static_cast<std::size_t>(res)] += static_cast<float>(pips(n));
                if (!robbed) node_rate[static_cast<std::size_t>(node)][static_cast<std::size_t>(res)] += pips(n) / 36.0f;
            }
        }
        row[8] = robbed ? 1.0f : 0.0f;
    }

    // Intersections.
    const Nodes blocked = catan::blocked_nodes(s);
    const Nodes all_nodes = (Nodes(1) << kNodes) - 1;
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        const Nodes open = initial ? (all_nodes & ~blocked) : (catan::road_endpoints(p.roads) & ~blocked);
        for (int f = 0; f < kNodes; ++f) {
            if (open >> f & 1) nodes[L.node_from_fast[static_cast<std::size_t>(f)] * GraphObsSpec::kNodeFeatures + 10 + k] = 1.0f;
        }
    }
    for (int node = 0; node < kNodes; ++node) {
        float* row = nodes + node * GraphObsSpec::kNodeFeatures;
        const int f = L.node_to_fast[static_cast<std::size_t>(node)];
        for (int k = 0; k < 2; ++k) {
            const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
            if (p.settlements >> f & 1) row[2 * k] = 1.0f;
            if (p.cities >> f & 1) row[2 * k + 1] = 1.0f;
        }
        const int kind = node_port_[static_cast<std::size_t>(node)];
        if (kind >= 0) row[4 + kind] = 1.0f;
        for (int r = 0; r < 5; ++r) row[12 + r] = node_pips[static_cast<std::size_t>(node)][static_cast<std::size_t>(r)] / 10.0f;
    }

    // Edges.
    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)];
        const Edges own = s.p[who].roads;
        const Edges open = catan::road_edges(s, who);
        for (int f = 0; f < kEdges; ++f) {
            float* row = edges + L.edge_from_fast[static_cast<std::size_t>(f)] * GraphObsSpec::kEdgeFeatures;
            if (own >> f & 1) row[k] = 1.0f;
            if (open >> f & 1) row[2 + k] = 1.0f;
        }
    }

    // Players.
    std::array<int, 5> played_total{};
    for (int k = 0; k < 2; ++k) {
        const auto played = played_development_cards(seats[static_cast<std::size_t>(k)]);
        for (int c = 0; c < 5; ++c) played_total[static_cast<std::size_t>(c)] += played[static_cast<std::size_t>(c)];
    }
    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)];
        const catan::Player& p = s.p[who];
        float* row = players + k * GraphObsSpec::kPlayerFeatures;
        int total = 0;
        for (int r = 0; r < 5; ++r) {
            row[r] = p.hand[r] / 10.0f;
            total += p.hand[r];
        }
        row[5] = total / 20.0f;
        const auto dev = development_cards(who);
        const auto played = played_development_cards(who);
        int held = 0;
        for (int c = 0; c < 5; ++c) held += dev[static_cast<std::size_t>(c)];
        row[6] = held / 5.0f;
        if (k == 0) {
            for (int c = 0; c < 5; ++c) row[7 + c] = dev[static_cast<std::size_t>(c)] / 5.0f;
            for (int c = 0; c < 4; ++c) {
                row[12 + c] = (owned_at_start_[static_cast<std::size_t>(who)][static_cast<std::size_t>(c)] &&
                               dev[static_cast<std::size_t>(c)] > 0) ? 1.0f : 0.0f;
            }
        }
        const int bought = last_bought_[static_cast<std::size_t>(who)];
        row[16] = bought == completed_turns_ ? 1.0f : 0.0f;
        row[17] = played[0] / 5.0f;
        row[18] = played[1] / 2.0f;
        row[19] = played[2] / 2.0f;
        row[20] = played[3] / 2.0f;
        const int pub = catan::public_points(s, who);
        row[21] = static_cast<float>(pub) / target;
        row[22] = static_cast<float>(k == 0 ? catan::total_points(s, who) : pub) / target;
        row[23] = (5 - pop(p.settlements)) / 5.0f;
        row[24] = (4 - pop(p.cities)) / 4.0f;
        row[25] = (15 - pop(p.roads)) / 15.0f;
        row[26] = s.road_len[who] / 15.0f;
        row[27] = s.longest_road == who ? 1.0f : 0.0f;
        row[28] = s.largest_army == who ? 1.0f : 0.0f;
        int owed = 0;
        if (s.phase == catan::DISCARD) {
            for (int i = 0; i < s.discard_count; ++i) {
                if (s.discards[i].player == who) owed = s.discards[i].remaining;
            }
        }
        row[29] = owed / 10.0f;
        row[30] = (who == s.turn_player && rolled) ? 1.0f : 0.0f;
        row[31] = p.played_dev ? 1.0f : 0.0f;
        row[32] = who == s.turn_player ? 1.0f : 0.0f;
        row[33] = who == 0 ? 1.0f : 0.0f;
        row[34] = bought < 0 ? 1.0f : std::min(1.0f, (completed_turns_ - bought) / 20.0f);
        std::array<float, 5> production{};
        for (int f = 0; f < kNodes; ++f) {
            const int weight = static_cast<int>(p.settlements >> f & 1) + 2 * static_cast<int>(p.cities >> f & 1);
            if (!weight) continue;
            const int node = L.node_from_fast[static_cast<std::size_t>(f)];
            for (int r = 0; r < 5; ++r) production[static_cast<std::size_t>(r)] += weight * node_rate[static_cast<std::size_t>(node)][static_cast<std::size_t>(r)];
        }
        for (int r = 0; r < 5; ++r) {
            row[35 + r] = production[static_cast<std::size_t>(r)] * 3.0f;
            row[40 + r] = p.ratio[r] / 4.0f;
        }
    }

    // Global.
    int prompt = 2;  // play_turn
    if (s.phase == catan::PLACE_SETTLEMENT) prompt = 0;
    else if (s.phase == catan::PLACE_ROAD) prompt = 1;
    else if (s.phase == catan::DISCARD) prompt = 3;
    else if (s.phase == catan::MOVE_ROBBER) prompt = 4;
    global[prompt] = 1.0f;
    global[7] = initial ? 1.0f : 0.0f;
    global[8] = s.phase == catan::ROAD_BUILDING ? 1.0f : 0.0f;
    global[9] = num_turns_ / 100.0f;
    for (int r = 0; r < 5; ++r) global[10 + r] = s.bank[r] / 19.0f;
    int deck = 0;
    for (int k = 0; k < 5; ++k) deck += s.deck[k];
    global[15] = deck / 25.0f;
    const auto mine = development_cards(me);
    for (int c = 0; c < 5; ++c) {
        const int unseen = kDevTotals[static_cast<std::size_t>(c)] - mine[static_cast<std::size_t>(c)] - played_total[static_cast<std::size_t>(c)];
        global[16 + c] = std::max(0, unseen) / 14.0f;
    }
    const auto my_odds = roll_odds(me);
    const auto opp_odds = roll_odds(opp);
    for (int i = 0; i < 11; ++i) {
        global[21 + i] = static_cast<float>(my_odds[static_cast<std::size_t>(i)]) * 5.0f;
        global[32 + i] = static_cast<float>(opp_odds[static_cast<std::size_t>(i)]) * 5.0f;
    }
    const catan::Dice& dice = s.dice;
    global[43] = dice.total_sevens[me] / 10.0f;
    global[44] = dice.total_sevens[opp] / 10.0f;
    if (dice.streak_player == me) global[45] = dice.streak_count / 5.0f;
    else if (dice.streak_player >= 0) global[46] = dice.streak_count / 5.0f;
    int cards = 0;
    for (std::uint8_t c : dice.deck) cards += c;
    global[47] = cards / 36.0f;
    for (int i = 0; i < dice.recent_len; ++i) global[48 + dice.recent[i] - 2] += 0.2f;
    global[59] = target / 15.0f;

    if (mask != nullptr) {
        std::fill(mask, mask + L.flat_size, std::uint8_t{0});
        if (s.cur == me && !catan::is_chance(s)) {
            std::uint8_t ids[catan::ACTIONS];
            const int n = legal(ids);
            for (int i = 0; i < n; ++i) {
                const int idx = flat_index(ids[i]);
                if (idx >= 0) mask[idx] = 1;
            }
        }
    }
}

// ---------------------------------------------------------------- the second format's extras

namespace {

constexpr std::array<int, 10> kNumbers{2, 3, 4, 5, 6, 8, 9, 10, 11, 12};
// road, settlement, city, development card (wood, brick, sheep, wheat, ore)
constexpr int kCosts[4][5] = {{1, 1, 0, 0, 0}, {1, 1, 1, 1, 0}, {0, 0, 0, 2, 3}, {0, 0, 1, 1, 1}};
// Per card type (knight, year of plenty, monopoly, road building, vp): what a count is divided by, and what
// a chance is multiplied by, so the rare types are not left an order of magnitude smaller than the rest.
constexpr float kCardCount[5] = {3.0f, 1.0f, 1.0f, 1.0f, 2.0f};
constexpr float kCardChance[5] = {1.0f, 4.0f, 4.0f, 4.0f, 2.0f};

// The longest trail over `roads` that uses each road once; a rival building (`walls`) ends a trail
// but may start it -- the engine's rule. With `on`, also the vertices of every trail of length `want`.
struct Trails {
    const catan::Topology& t = catan::topology();
    Nodes walls{};
    int want{-1};
    Nodes on{};
    int best{};
    std::array<int, 17> path{};

    void walk(int node, Edges roads, int length) {
        path[static_cast<std::size_t>(length)] = node;
        best = std::max(best, length);
        if (length == want) {
            for (int i = 0; i <= length; ++i) on |= Nodes(1) << path[static_cast<std::size_t>(i)];
        }
        if (length > 0 && (walls >> node & 1)) return;
        for (int k = 0; k < t.node_edge_count[node]; ++k) {
            const int e = t.node_edges[node][k];
            const Edges bit = Edges(1) << e;
            if (!(roads & bit)) continue;
            const int next = t.edge_nodes[e][0] == node ? t.edge_nodes[e][1] : t.edge_nodes[e][0];
            walk(next, roads & ~bit, length + 1);
        }
    }
    int run(Edges roads) {
        best = 0;
        for (Nodes m = catan::road_endpoints(roads); m; m &= m - 1) walk(std::countr_zero(m), roads, 0);
        return best;
    }
};

int longest_trail(Edges roads, Nodes walls) {
    Trails trails;
    trails.walls = walls;
    return trails.run(roads);
}

}  // namespace

std::array<int, 11> FastGame::dice_deck() const {
    std::array<int, 11> out{};
    for (int i = 0; i < 11; ++i) out[static_cast<std::size_t>(i)] = state_.dice.deck[i];
    return out;
}

void FastGame::encode_extras(int seat, float* tiles, float* nodes, float* edges, float* players,
                             float* global) const {
    const FastLayout& L = FastLayout::get();
    const catan::Topology& t = catan::topology();
    const catan::State& s = state_;
    const std::array<int, 2> seats{seat, 1 - seat};
    const int TF = GraphObsSpec2::kTileFeatures, NF = GraphObsSpec2::kNodeFeatures, EF = GraphObsSpec2::kEdgeFeatures;
    const int PF = GraphObsSpec2::kPlayerFeatures;
    const int T0 = GraphObsSpec::kTileFeatures, N0 = GraphObsSpec::kNodeFeatures, E0 = GraphObsSpec::kEdgeFeatures;
    const int P0 = GraphObsSpec::kPlayerFeatures, G0 = GraphObsSpec::kGlobalFeatures;
    const bool initial = s.phase == catan::PLACE_SETTLEMENT || s.phase == catan::PLACE_ROAD;
    const bool rolled = !initial && !s.pre_roll;
    const auto next_roll = roll_odds(rolled ? 1 - s.turn_player : s.turn_player);
    const Nodes all_nodes = (Nodes(1) << kNodes) - 1;
    const Nodes open = all_nodes & ~catan::blocked_nodes(s);   // free under the distance rule
    std::array<Nodes, 2> built{};
    for (int k = 0; k < 2; ++k) built[static_cast<std::size_t>(k)] = s.p[seats[static_cast<std::size_t>(k)]].settlements | s.p[seats[static_cast<std::size_t>(k)]].cities;
    int deck_cards = 0;
    for (std::uint8_t c : s.dice.deck) deck_cards += c;
    const auto deck_share = [&](int number) {   // odds of this total from the cards left (a short deck is refilled)
        return deck_cards >= 13 ? static_cast<float>(s.dice.deck[number - 2]) / static_cast<float>(deck_cards)
                                : static_cast<float>(catan::DICE_DECK[number - 2]) / 36.0f;
    };

    // ---- hexes
    Nodes shield_nodes = 0;   // friendly robber: any player below friendly_robber_points shields its hexes (mover included)
    for (int k = 0; k < 2; ++k) {
        if (catan::public_points(s, seats[static_cast<std::size_t>(k)]) < config_.friendly_robber_points) {
            shield_nodes |= built[static_cast<std::size_t>(k)];
        }
    }
    std::array<std::array<bool, kTiles>, 2> may{};   // [k][fast tile]: seat k may put the robber there
    {
        bool any = false;
        for (int f = 0; f < kTiles; ++f) {
            const bool ok = f != s.robber && !(t.tile_mask[f] & shield_nodes);
            may[0][static_cast<std::size_t>(f)] = may[1][static_cast<std::size_t>(f)] = ok;
            any = any || ok;
        }
        if (!any) {   // nowhere is free: the rule lapses
            for (int f = 0; f < kTiles; ++f) {
                may[0][static_cast<std::size_t>(f)] = may[1][static_cast<std::size_t>(f)] = f != s.robber;
            }
        }
    }
    for (int r = 0; r < kTiles; ++r) {
        float* row = tiles + r * TF;
        const int f = L.tile_to_fast[static_cast<std::size_t>(r)];
        const int n = tile_number_[static_cast<std::size_t>(r)];
        row[6] = 0.0f;   // the number as a single value is replaced by the switches
        for (int i = 0; i < 10; ++i) {
            if (n == kNumbers[static_cast<std::size_t>(i)]) row[T0 + i] = 1.0f;
        }
        for (int k = 0; k < 2; ++k) {
            const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            if (n > 0) row[T0 + 10 + k] = static_cast<float>(weight * pips(n)) / 36.0f * 3.0f;
            row[T0 + 12 + k] = may[static_cast<std::size_t>(k)][static_cast<std::size_t>(f)] ? 1.0f : 0.0f;
            row[T0 + 14 + k] = static_cast<float>(weight) / 3.0f;
        }
    }

    // ---- vertices
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        const Nodes walls = built[static_cast<std::size_t>(1 - k)];
        const Edges taken = s.p[0].roads | s.p[1].roads;
        // Roads needed to reach each vertex: out from this seat's network along free edges, never through a rival building.
        Nodes frontier = (built[static_cast<std::size_t>(k)] | catan::road_endpoints(p.roads)) & ~walls, seen = frontier;
        for (int step = 0; frontier; ++step) {
            Nodes next = 0;
            for (Nodes m = frontier; m; m &= m - 1) {
                const int node = std::countr_zero(m);
                if (open >> node & 1) {
                    float* row = nodes + L.node_from_fast[static_cast<std::size_t>(node)] * NF;
                    row[N0 + k] = static_cast<float>(6 - std::min(step, 6)) / 6.0f;
                    row[N0 + 2 + k] = 1.0f;
                }
                for (int j = 0; j < t.node_edge_count[node]; ++j) {
                    const int e = t.node_edges[node][j];
                    if (taken >> e & 1) continue;
                    next |= Nodes(1) << (t.edge_nodes[e][0] == node ? t.edge_nodes[e][1] : t.edge_nodes[e][0]);
                }
            }
            next &= ~seen;
            seen |= next;
            frontier = next & ~walls;
        }
        // The longest road: its vertices, and the free spots where a rival building would shorten it.
        if (pop(p.roads) >= 5) {
            Trails trails;
            trails.walls = walls;
            trails.want = s.road_len[seats[static_cast<std::size_t>(k)]];
            trails.run(p.roads);
            for (Nodes m = trails.on; m; m &= m - 1) {
                const int node = std::countr_zero(m);
                float* row = nodes + L.node_from_fast[static_cast<std::size_t>(node)] * NF;
                row[N0 + 4 + k] = 1.0f;
                if ((open >> node & 1) && longest_trail(p.roads, walls | (Nodes(1) << node)) < trails.want) {
                    row[N0 + 6 + k] = 1.0f;
                }
            }
        }
    }
    for (int r = 0; r < kTiles; ++r) {
        const int n = tile_number_[static_cast<std::size_t>(r)];
        const int f = L.tile_to_fast[static_cast<std::size_t>(r)];
        if (n == 0 || f == s.robber) continue;
        for (int j = 0; j < 6; ++j) {
            nodes[L.node_from_fast[t.tile_nodes[f][j]] * NF + N0 + 8] += deck_share(n) * 2.0f;
        }
    }

    // ---- edges: each seat's longest road if it built there
    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)];
        const catan::Player& p = s.p[who];
        if (pop(p.roads) >= 15) continue;
        const Edges can = catan::road_edges(s, who);
        for (int e = 0; e < kEdges; ++e) {
            if (!(can >> e & 1)) continue;
            edges[L.edge_from_fast[static_cast<std::size_t>(e)] * EF + E0 + k] =
                static_cast<float>(longest_trail(p.roads | (Edges(1) << e), built[static_cast<std::size_t>(1 - k)])) / 15.0f;
        }
    }

    // ---- players
    std::array<int, 5> unseen{};   // cppanatron card order; what the viewer has not seen
    int unseen_total = 0;
    for (int c = 0; c < 5; ++c) {
        unseen[static_cast<std::size_t>(c)] = static_cast<int>(std::lround(global[16 + c] * 14.0f));
        unseen_total += unseen[static_cast<std::size_t>(c)];
    }
    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)], other = 1 - who;
        const catan::Player& p = s.p[who];
        float* row = players + k * PF;
        int hand = 0, trades = 0;
        for (int r = 0; r < 5; ++r) {
            hand += p.hand[r];
            trades += p.hand[r] / p.ratio[r];
        }
        for (int c = 0; c < 4; ++c) {
            int missing = 0, spare = 0;
            for (int r = 0; r < 5; ++r) {
                missing += std::max(0, kCosts[c][r] - p.hand[r]);
                spare += std::max(0, p.hand[r] - kCosts[c][r]) / p.ratio[r];
            }
            row[P0 + c] = missing == 0 ? 1.0f : 0.0f;
            row[P0 + 4 + c] = spare >= missing ? 1.0f : 0.0f;
            row[P0 + 8 + c] = static_cast<float>(missing) / 3.0f;
        }
        row[P0 + 12] = static_cast<float>(std::min(trades, 4)) / 2.0f;
        for (int f = 0; f < kTiles; ++f) {
            const int number = board_.numbers[f], res = board_.resources[f];
            if (number == 0 || res < 0) continue;
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            if (weight == 0) continue;
            row[P0 + 18 + res] += static_cast<float>(weight * pips(number)) / 36.0f * 3.0f;   // the robber ignored
            if (f == s.robber) continue;
            row[P0 + 13 + res] += static_cast<float>(weight) * static_cast<float>(next_roll[static_cast<std::size_t>(number - 2)]) * 3.0f;
            for (int i = 0; i < 10; ++i) {
                if (number == kNumbers[static_cast<std::size_t>(i)]) row[P0 + 28 + i] += static_cast<float>(weight) / 4.0f;
            }
        }
        const bool discards = hand > rules_.discard_limit;
        row[P0 + 23] = discards ? 1.0f : 0.0f;
        row[P0 + 24] = discards ? static_cast<float>(hand / 2) / 10.0f : 0.0f;
        const int points = k == 0 ? catan::total_points(s, who) : catan::public_points(s, who);
        row[P0 + 25] = static_cast<float>(std::max(0, rules_.victory_points_to_win - points)) / 15.0f;
        const int knights = p.played[catan::KNIGHT], their_knights = s.p[other].played[catan::KNIGHT];
        row[P0 + 26] = s.largest_army == who ? 0.0f
            : static_cast<float>(std::min(6, std::max(3, their_knights + 1) - knights)) / 3.0f;
        row[P0 + 27] = s.longest_road == who ? 0.0f
            : static_cast<float>(std::min(10, std::max(5, s.road_len[other] + 1) - s.road_len[who])) / 5.0f;
        const auto dev = development_cards(who);
        int held = 0;
        for (int c = 0; c < 5; ++c) held += dev[static_cast<std::size_t>(c)];
        for (int c = 0; c < 5; ++c) {
            const float count = k == 0 ? static_cast<float>(dev[static_cast<std::size_t>(c)])
                : (unseen_total > 0 ? static_cast<float>(held * unseen[static_cast<std::size_t>(c)]) / static_cast<float>(unseen_total) : 0.0f);
            row[P0 + 38 + c] = count / kCardCount[c];
        }
    }

    // ---- global
    int deck = 0;
    for (int c = 0; c < 5; ++c) deck += s.deck[c];
    if (deck > 0 && unseen_total > 0) {
        for (int c = 0; c < 5; ++c) {
            global[G0 + c] = kCardChance[c] * static_cast<float>(unseen[static_cast<std::size_t>(c)]) / static_cast<float>(unseen_total);
        }
    }
    global[G0 + 5] = static_cast<float>(s.free_roads) / 2.0f;
}

// ---------------------------------------------------------------- the third format's extras

void FastGame::encode_extras3(int seat, float* nodes, const float* edges, float* players, float* global) const {
    const FastLayout& L = FastLayout::get();
    const catan::Topology& t = catan::topology();
    const catan::State& s = state_;
    const std::array<int, 2> seats{seat, 1 - seat};
    const int NF = GraphObsSpec3::kNodeFeatures, N0 = GraphObsSpec2::kNodeFeatures;
    const int PF = GraphObsSpec3::kPlayerFeatures, P0 = GraphObsSpec2::kPlayerFeatures;
    const int G0 = GraphObsSpec2::kGlobalFeatures;
    const int EF = GraphObsSpec3::kEdgeFeatures, E0 = GraphObsSpec::kEdgeFeatures;
    const bool initial = s.phase == catan::PLACE_SETTLEMENT || s.phase == catan::PLACE_ROAD;
    const bool rolled = !initial && !s.pre_roll;
    const float seven = static_cast<float>(roll_odds(rolled ? 1 - s.turn_player : s.turn_player)[5]);
    const Nodes all_nodes = (Nodes(1) << kNodes) - 1;
    const Nodes open = all_nodes & ~catan::blocked_nodes(s);   // free under the distance rule
    // What the viewer has not seen of each card (fast order), from the first format's counts (cppanatron order).
    int unseen[5], unseen_total = 0;
    for (int c = 0; c < 5; ++c) {
        unseen[kToFastCard[static_cast<std::size_t>(c)]] = static_cast<int>(std::lround(global[16 + c] * 14.0f));
    }
    for (int c = 0; c < 5; ++c) unseen_total += unseen[c];

    // Income per roll of each resource at the plain dice odds, the robber's hex left out.
    float rate[2][5] = {};
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        for (int f = 0; f < kTiles; ++f) {
            const int number = board_.numbers[f], res = board_.resources[f];
            if (number == 0 || res < 0 || f == s.robber) continue;
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            rate[k][res] += static_cast<float>(weight * pips(number)) / 36.0f;
        }
    }
    // Turns until a hand and its income pay a cost, the surplus traded at the bank; a turn brings two rolls
    // (both players roll). 11 = not within ten turns.
    const auto turns_to_pay = [](const catan::Player& q, const float* income, const int* cost) {
        for (int turn = 0; turn <= 10; ++turn) {
            float missing = 0.0f, trades = 0.0f;
            for (int r = 0; r < 5; ++r) {
                const float have = static_cast<float>(q.hand[r]) + 2.0f * static_cast<float>(turn) * income[r];
                if (have < static_cast<float>(cost[r])) missing += static_cast<float>(cost[r]) - have;
                else if (turn == 0) trades += static_cast<float>((q.hand[r] - cost[r]) / q.ratio[r]);   // whole trades now
                else trades += (have - static_cast<float>(cost[r])) / static_cast<float>(q.ratio[r]);
            }
            if (trades >= missing) return turn;
        }
        return 11;
    };
    // Roads each player needs to reach every vertex: out from its network along free edges, never through a
    // rival building. 9 = more than five.
    std::uint8_t reach[2][kNodes];
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        const catan::Player& rival = s.p[seats[static_cast<std::size_t>(1 - k)]];
        std::fill(reach[k], reach[k] + kNodes, std::uint8_t{9});
        const Nodes walls = rival.settlements | rival.cities;
        const Edges taken = p.roads | rival.roads;
        Nodes frontier = (p.settlements | p.cities | catan::road_endpoints(p.roads)) & ~walls, seen = frontier;
        for (int step = 0; step <= 5 && frontier; ++step) {
            Nodes next = 0;
            for (Nodes m = frontier; m; m &= m - 1) {
                const int node = std::countr_zero(m);
                reach[k][node] = static_cast<std::uint8_t>(step);
                for (int j = 0; j < t.node_edge_count[node]; ++j) {
                    const int e = t.node_edges[node][j];
                    if (taken >> e & 1) continue;
                    next |= Nodes(1) << (t.edge_nodes[e][0] == node ? t.edge_nodes[e][1] : t.edge_nodes[e][0]);
                }
            }
            next &= ~seen;
            seen |= next;
            frontier = next & ~walls;
        }
    }

    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)], other = 1 - who;
        const catan::Player& p = s.p[who];
        const catan::Player& rival = s.p[other];
        const std::uint8_t* mine = reach[k];
        const std::uint8_t* theirs = reach[1 - k];
        float* row = players + k * PF + P0;
        int hand = 0;
        for (int r = 0; r < 5; ++r) hand += p.hand[r];
        const int settlements = pop(p.settlements), cities = pop(p.cities), roads = pop(p.roads);

        // [0..3] turns until it can pay for each purchase
        for (int c = 0; c < 4; ++c) row[c] = static_cast<float>(turns_to_pay(p, rate[k], kCosts[c])) / 11.0f;
        // [4] cards it expects to lose to a seven on the next roll
        if (hand > rules_.discard_limit) row[4] = seven * static_cast<float>(hand / 2);

        // [5] victory points it can add now with this hand: a lower bound
        const int spots = pop(open & catan::road_endpoints(p.roads));
        const int max_city = std::max(0, std::min({2, 4 - cities, settlements}));
        const int max_settle = std::max(0, std::min({1, 5 - settlements, spots}));
        int max_road = 0;   // Longest Road with one more road
        if (s.longest_road != who && roads < 15) {
            int best = 0;
            for (int e = 0; e < kEdges; ++e) {
                best = std::max(best, static_cast<int>(std::lround(edges[e * EF + E0 + k] * 15.0f)));
            }
            if (best >= std::max(5, s.road_len[other] + 1)) max_road = 1;
        }
        // The most points the hand buys: cities, a settlement and the road, with bank trades for what is missing.
        // `free_road`: the road costs nothing (Road Building); `wild`: cards of any kind added (Year of Plenty).
        const auto buys = [&](bool free_road, int wild) {
            int most = 0;
            for (int nc = 0; nc <= max_city; ++nc) {
                for (int ns = 0; ns <= max_settle; ++ns) {
                    for (int nr = 0; nr <= max_road; ++nr) {
                        int missing = 0, trades = 0;
                        for (int r = 0; r < 5; ++r) {
                            const int cost = nc * kCosts[2][r] + ns * kCosts[1][r] + (free_road ? 0 : nr * kCosts[0][r]);
                            if (p.hand[r] < cost) missing += cost - p.hand[r];
                            else trades += (p.hand[r] - cost) / p.ratio[r];
                        }
                        if (trades + wild >= missing) most = std::max(most, nc + ns + 2 * nr);
                    }
                }
            }
            return most;
        };
        const int base = buys(false, 0);
        // What one development card adds on top (one card a turn): knight, Road Building, Year of Plenty.
        const bool army = s.largest_army != who &&
            std::max(3, rival.played[catan::KNIGHT] + 1) - p.played[catan::KNIGHT] == 1;
        const int cards[3] = {catan::KNIGHT, catan::ROAD_BUILDING_CARD, catan::YEAR_OF_PLENTY_CARD};
        const int adds[3] = {army ? 2 : 0, buys(true, 0) - base, buys(false, 2) - base};
        int held = 0, fresh = 0;
        for (int c = 0; c < 5; ++c) {
            held += p.dev[c];
            fresh += p.bought[c];
        }
        const int playable = p.played_dev ? 0 : std::min(held - fresh, unseen_total);
        // The chance that the opponent holds a card of a kind among those it may play, from the unseen cards.
        const auto holds = [&](int card) {
            float none = 1.0f;
            for (int j = 0; j < playable; ++j) {
                none *= static_cast<float>(std::max(0, unseen_total - unseen[card] - j)) / static_cast<float>(unseen_total - j);
            }
            return 1.0f - none;
        };
        float gain = static_cast<float>(base);
        if (k == 0) {            // the viewer's own cards: the best one it may play (not one bought this turn)
            int best = 0;
            for (int i = 0; i < 3; ++i) {
                if (!p.played_dev && p.dev[cards[i]] > p.bought[cards[i]]) best = std::max(best, adds[i]);
            }
            gain += static_cast<float>(best);
        } else {                 // the opponent's are hidden: each card at the chance that it holds one
            if (unseen_total > 0) {
                gain += static_cast<float>(held * unseen[catan::VICTORY_POINT]) / static_cast<float>(unseen_total);
            }
            float sum = 0.0f;
            int most = 0;
            for (int i = 0; i < 3; ++i) {
                sum += holds(cards[i]) * static_cast<float>(adds[i]);
                most = std::max(most, adds[i]);
            }
            gain += std::min(sum, static_cast<float>(most));
        }
        row[5] = std::min(gain, 4.0f) / 4.0f;

        // [6..14] open spots by who reaches them: sooner than the rival, as soon, and three and four roads away.
        // [19..24] each port: the nearest open spot on one.   Vertex rows: how soon it can pay for a spot.
        int secure = 0, secure_sum = 0, secure_best = 0, level = 0, level_best = 0, far[2] = {0, 0}, far_best[2] = {0, 0};
        int nearest[6] = {9, 9, 9, 9, 9, 9};
        for (Nodes m = open; m; m &= m - 1) {
            const int node = std::countr_zero(m), pays = board_.node_pips[node], away = mine[node];
            if (away > 5) continue;
            if (away == 3 || away == 4) {
                ++far[away - 3];
                far_best[away - 3] = std::max(far_best[away - 3], pays);
            }
            if (away < theirs[node]) {
                ++secure;
                secure_sum += pays;
                secure_best = std::max(secure_best, pays);
            } else if (away == theirs[node]) {
                ++level;
                level_best = std::max(level_best, pays);
            }
            if (board_.node_port[node] >= -1) {
                int& near = nearest[board_.node_port[node] + 1];
                near = std::min(near, away);
            }
            if (settlements < 5 && roads + away <= 15) {
                int cost[5];
                for (int r = 0; r < 5; ++r) cost[r] = away * kCosts[0][r] + kCosts[1][r];
                nodes[L.node_from_fast[static_cast<std::size_t>(node)] * NF + N0 + k] =
                    static_cast<float>(11 - turns_to_pay(p, rate[k], cost)) / 11.0f;
            }
        }
        row[6] = static_cast<float>(std::min(secure, 8)) / 8.0f;
        row[7] = static_cast<float>(std::min(secure_sum, 80)) / 40.0f;
        row[8] = static_cast<float>(secure_best) / 15.0f;
        row[9] = static_cast<float>(std::min(level, 4)) / 4.0f;
        row[10] = static_cast<float>(level_best) / 15.0f;
        for (int i = 0; i < 2; ++i) {
            row[11 + 2 * i] = static_cast<float>(std::min(far[i], 6)) / 6.0f;
            row[12 + 2 * i] = static_cast<float>(far_best[i]) / 15.0f;
        }

        // [15..18] what the robber can take: its two best hexes, the share of its income on hexes the rival
        // also uses, and its best hex the rival does not use.
        float top = 0.0f, second = 0.0f, all = 0.0f, shared = 0.0f, alone = 0.0f;
        const Nodes built_on = p.settlements | p.cities, rival_on = rival.settlements | rival.cities;
        for (int f = 0; f < kTiles; ++f) {
            if (!(built_on & t.tile_mask[f]) || board_.resources[f] < 0) continue;
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            const float income = static_cast<float>(weight * pips(board_.numbers[f])) / 36.0f;
            all += income;
            if (rival_on & t.tile_mask[f]) shared += income;
            else alone = std::max(alone, income);
            if (income > top) {
                second = top;
                top = income;
            } else {
                second = std::max(second, income);
            }
        }
        row[15] = top * 3.0f;
        row[16] = second * 3.0f;
        row[17] = all > 0.0f ? shared / all : 0.0f;
        row[18] = alone * 3.0f;

        // [19..24] ports: how near the closest open spot on each is (the ports it holds are in its trade ratios)
        for (int kind = -1; kind < 5; ++kind) {
            const int near = nearest[kind + 1];
            row[20 + kind] = near <= 4 ? static_cast<float>(5 - near) / 6.0f : 0.0f;
        }
        // [25] how many resources it produces
        int kinds = 0;
        for (int r = 0; r < 5; ++r) kinds += rate[k][r] > 0.0f;
        row[25] = static_cast<float>(kinds) / 5.0f;
        // [26] Monopoly: the most cards of one resource in the rival's hand, times the chance that it holds one it may play
        int haul = 0;
        for (int r = 0; r < 5; ++r) haul = std::max<int>(haul, rival.hand[r]);
        const float monopoly = k == 0
            ? ((!p.played_dev && p.dev[catan::MONOPOLY_CARD] > p.bought[catan::MONOPOLY_CARD]) ? 1.0f : 0.0f)
            : holds(catan::MONOPOLY_CARD);
        row[26] = monopoly * static_cast<float>(std::min(haul, 12)) / 6.0f;
    }

    // ---- global: production of each resource over the whole board, and the best open spots anywhere
    float supply[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int f = 0; f < kTiles; ++f) {
        if (board_.resources[f] >= 0) supply[board_.resources[f]] += static_cast<float>(pips(board_.numbers[f])) / 36.0f;
    }
    for (int r = 0; r < 5; ++r) global[G0 + r] = supply[r] * 2.0f;
    int richest[4] = {0, 0, 0, 0};
    for (Nodes m = open; m; m &= m - 1) {
        int pays = board_.node_pips[std::countr_zero(m)];
        for (int& kept : richest) {
            if (pays > kept) std::swap(pays, kept);
        }
    }
    for (int i = 0; i < 4; ++i) global[G0 + 5 + i] = static_cast<float>(richest[i]) / 15.0f;
}

// ---------------------------------------------------------------- the fourth format's extras

void FastGame::encode_extras4(int seat, float* tiles, float* nodes, float* players) const {
    const FastLayout& L = FastLayout::get();
    const catan::Topology& t = catan::topology();
    const catan::State& s = state_;
    const std::array<int, 2> seats{seat, 1 - seat};
    const int TF = GraphObsSpec4::kTileFeatures, T0 = GraphObsSpec3::kTileFeatures;
    const int NF = GraphObsSpec4::kNodeFeatures, N0 = GraphObsSpec3::kNodeFeatures;
    const int PF = GraphObsSpec4::kPlayerFeatures, P0 = GraphObsSpec3::kPlayerFeatures;
    const bool initial = s.phase == catan::PLACE_SETTLEMENT || s.phase == catan::PLACE_ROAD;
    const bool rolled = !initial && !s.pre_roll;
    const int roller = initial ? static_cast<int>(s.turn_player)
                               : (rolled ? 1 - s.turn_player : static_cast<int>(s.turn_player));
    const auto odds_first = roll_odds(roller);
    const Nodes all_nodes = (Nodes(1) << kNodes) - 1;
    const Nodes open = all_nodes & ~catan::blocked_nodes(s);

    int deck_cards = 0;
    for (std::uint8_t c : s.dice.deck) deck_cards += c;
    const int reshuffle = catan::DICE_RESHUFFLE_BELOW;
    const int rolls_in_deck = std::max(0, deck_cards - reshuffle + 1);
    const auto deck_share = [&](int number) {
        return (config_.balanced_dice && deck_cards >= reshuffle)
            ? static_cast<float>(s.dice.deck[number - 2]) / static_cast<float>(deck_cards)
            : static_cast<float>(catan::DICE_DECK[number - 2]) / 36.0f;
    };
    int unseen_cpp[5] = {}, unseen_total = 0;
    {
        std::array<int, 5> played_tot{};
        for (int p_i = 0; p_i < 2; ++p_i) {
            const auto pl = played_development_cards(p_i);
            for (int c = 0; c < 5; ++c) played_tot[static_cast<std::size_t>(c)] += pl[static_cast<std::size_t>(c)];
        }
        const auto mine_dev = development_cards(seat);
        for (int c = 0; c < 5; ++c) {
            unseen_cpp[c] = std::max(0, kDevTotals[static_cast<std::size_t>(c)] -
                                            mine_dev[static_cast<std::size_t>(c)] -
                                            played_tot[static_cast<std::size_t>(c)]);
            unseen_total += unseen_cpp[c];
        }
    }
    const auto binom = [](int n, int r) -> double {
        if (r < 0 || r > n) return 0.0;
        r = std::min(r, n - r);
        double res = 1.0;
        for (int i = 1; i <= r; ++i) res = res * static_cast<double>(n - r + i) / static_cast<double>(i);
        return res;
    };

    // ---- hexes: live-deck income each player loses per roll if the robber sits here
    for (int r = 0; r < kTiles; ++r) {
        const int n = tile_number_[static_cast<std::size_t>(r)];
        if (n <= 0) continue;
        const int f = L.tile_to_fast[static_cast<std::size_t>(r)];
        const float share = deck_share(n);
        float* row = tiles + r * TF + T0;
        for (int k = 0; k < 2; ++k) {
            const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            row[k] = static_cast<float>(weight) * share * 3.0f;
        }
    }

    // ---- short-horizon Balanced Dice income per roll (exact next roll, live deck until reshuffle, plain after)
    float rate_first[2][5] = {}, rate_deck[2][5] = {}, rate_plain[2][5] = {};
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        for (int f = 0; f < kTiles; ++f) {
            const int number = board_.numbers[f], res = board_.resources[f];
            if (number == 0 || res < 0 || f == s.robber) continue;
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            if (weight == 0) continue;
            rate_first[k][res] += static_cast<float>(weight) * static_cast<float>(odds_first[static_cast<std::size_t>(number - 2)]);
            rate_deck[k][res] += static_cast<float>(weight) * deck_share(number);
            rate_plain[k][res] += static_cast<float>(weight * pips(number)) / 36.0f;
        }
    }
    const auto turns_to_pay_bal = [&](const catan::Player& q, int k, const int* cost) {
        for (int turn = 0; turn <= 10; ++turn) {
            float missing = 0.0f, trades = 0.0f;
            const int total_rolls = 2 * turn;
            const int deck_more = total_rolls > 0 ? std::min(total_rolls - 1, std::max(0, rolls_in_deck - 1)) : 0;
            const int plain_more = total_rolls > 0 ? (total_rolls - 1 - deck_more) : 0;
            for (int r = 0; r < 5; ++r) {
                const float have = turn == 0
                    ? static_cast<float>(q.hand[r])
                    : static_cast<float>(q.hand[r]) + rate_first[k][r] +
                          static_cast<float>(deck_more) * rate_deck[k][r] +
                          static_cast<float>(plain_more) * rate_plain[k][r];
                if (have < static_cast<float>(cost[r])) missing += static_cast<float>(cost[r]) - have;
                else if (turn == 0) trades += static_cast<float>((q.hand[r] - cost[r]) / q.ratio[r]);
                else trades += (have - static_cast<float>(cost[r])) / static_cast<float>(q.ratio[r]);
            }
            if (trades >= missing) return turn;
        }
        return 11;
    };

    // Roads each player needs to reach every vertex (as encode_extras3).
    std::uint8_t reach[2][kNodes];
    for (int k = 0; k < 2; ++k) {
        const catan::Player& p = s.p[seats[static_cast<std::size_t>(k)]];
        const catan::Player& rival = s.p[seats[static_cast<std::size_t>(1 - k)]];
        std::fill(reach[k], reach[k] + kNodes, std::uint8_t{9});
        const Nodes walls = rival.settlements | rival.cities;
        const Edges taken = p.roads | rival.roads;
        Nodes frontier = (p.settlements | p.cities | catan::road_endpoints(p.roads)) & ~walls, seen = frontier;
        for (int step = 0; step <= 5 && frontier; ++step) {
            Nodes next = 0;
            for (Nodes m = frontier; m; m &= m - 1) {
                const int node = std::countr_zero(m);
                reach[k][node] = static_cast<std::uint8_t>(step);
                for (int j = 0; j < t.node_edge_count[node]; ++j) {
                    const int e = t.node_edges[node][j];
                    if (taken >> e & 1) continue;
                    next |= Nodes(1) << (t.edge_nodes[e][0] == node ? t.edge_nodes[e][1] : t.edge_nodes[e][0]);
                }
            }
            next &= ~seen;
            seen |= next;
            frontier = next & ~walls;
        }
    }

    // Exact total cards paid to each seat on each non-7 roll total, respecting robber and bank shortages.
    int roll_gain[13][2] = {};
    for (int tot = 2; tot <= 12; ++tot) {
        if (tot == 7) continue;
        int gains[2][5] = {};
        for (int j = 0; j < board_.number_tile_count[tot]; ++j) {
            const int f = board_.number_tiles[tot][j];
            if (f == s.robber) continue;
            const int res = board_.resources[f];
            if (res < 0) continue;
            for (int p_idx = 0; p_idx < 2; ++p_idx) {
                gains[p_idx][res] += pop(s.p[p_idx].settlements & t.tile_mask[f]) +
                                     2 * pop(s.p[p_idx].cities & t.tile_mask[f]);
            }
        }
        for (int r = 0; r < 5; ++r) {
            const int demand = gains[0][r] + gains[1][r];
            if (s.bank[r] < demand) {
                if (gains[0][r] && gains[1][r]) continue;
                roll_gain[tot][gains[0][r] ? 0 : 1] += s.bank[r];
            } else {
                roll_gain[tot][0] += gains[0][r];
                roll_gain[tot][1] += gains[1][r];
            }
        }
    }

    for (int k = 0; k < 2; ++k) {
        const int who = seats[static_cast<std::size_t>(k)], other = 1 - who;
        const catan::Player& p = s.p[who];
        const catan::Player& rival = s.p[other];
        float* row = players + k * PF + P0;
        int hand = 0;
        for (int r = 0; r < 5; ++r) hand += p.hand[r];
        const int settlements = pop(p.settlements), roads = pop(p.roads);

        // [0..3] turns until each purchase is affordable under short-horizon Balanced Dice
        for (int c = 0; c < 4; ++c) row[c] = static_cast<float>(turns_to_pay_bal(p, k, kCosts[c])) / 11.0f;

        // Vertex rows: how soon each player can pay for roads + settlement under Balanced Dice
        if (settlements < 5) {
            for (Nodes m = open; m; m &= m - 1) {
                const int node = std::countr_zero(m), away = reach[k][node];
                if (away > 5 || roads + away > 15) continue;
                int cost[5];
                for (int r = 0; r < 5; ++r) cost[r] = away * kCosts[0][r] + kCosts[1][r];
                nodes[L.node_from_fast[static_cast<std::size_t>(node)] * NF + N0 + k] =
                    static_cast<float>(11 - turns_to_pay_bal(p, k, cost)) / 11.0f;
            }
        }

        // [4..7] robber exposure at live Balanced Dice deck odds
        float top = 0.0f, second = 0.0f, all = 0.0f, shared = 0.0f, alone = 0.0f;
        const Nodes built_on = p.settlements | p.cities, rival_on = rival.settlements | rival.cities;
        for (int f = 0; f < kTiles; ++f) {
            if (!(built_on & t.tile_mask[f]) || board_.resources[f] < 0 || board_.numbers[f] == 0) continue;
            const int weight = pop(p.settlements & t.tile_mask[f]) + 2 * pop(p.cities & t.tile_mask[f]);
            const float income = static_cast<float>(weight) * deck_share(board_.numbers[f]);
            all += income;
            if (rival_on & t.tile_mask[f]) shared += income;
            else alone = std::max(alone, income);
            if (income > top) {
                second = top;
                top = income;
            } else {
                second = std::max(second, income);
            }
        }
        row[4] = top * 3.0f;
        row[5] = second * 3.0f;
        row[6] = all > 0.0f ? shared / all : 0.0f;
        row[7] = alone * 3.0f;

        // [8..9] expected cards lost (/ 5) and probability of being sevened out across all rolls before
        // `who` can next spend (post-discard, capturing 2-roll danger when ending a turn at 8 or 9 cards).
        int owed = 0;
        if (s.phase == catan::DISCARD) {
            for (int i = 0; i < s.discard_count; ++i) {
                if (s.discards[i].player == who) owed = s.discards[i].remaining;
            }
        }
        const int post_hand = std::max(0, hand - owed);
        float exp_lost = 0.0f, p_seven = 0.0f;
        if (!initial) {
            const float p7_first = static_cast<float>(odds_first[5]);
            if (post_hand > rules_.discard_limit) {
                exp_lost += p7_first * static_cast<float>(post_hand / 2);
                p_seven += p7_first;
            }
            if (who != roller) {
                for (int tot = 2; tot <= 12; ++tot) {
                    if (tot == 7) continue;
                    const float p_tot = static_cast<float>(odds_first[static_cast<std::size_t>(tot - 2)]);
                    if (p_tot <= 0.0f) continue;
                    const int h2 = post_hand + roll_gain[tot][who];
                    if (h2 <= rules_.discard_limit) continue;
                    float p7_second = static_cast<float>(catan::DICE_DECK[5]) / 36.0f;
                    if (config_.balanced_dice) {
                        catan::Dice d2 = s.dice;
                        d2.draw(tot, roller);
                        std::uint32_t w2[11];
                        d2.weights(who, w2);
                        double sum2 = 0.0;
                        for (std::uint32_t x : w2) sum2 += x;
                        if (sum2 > 0.0) p7_second = static_cast<float>(w2[5] / sum2);
                    }
                    exp_lost += p_tot * p7_second * static_cast<float>(h2 / 2);
                    p_seven += p_tot * p7_second;
                }
            }
        }
        row[8] = exp_lost / 5.0f;
        row[9] = p_seven;

        // [10..14] dev cards by type and [15] Monopoly threat, conditioned on #VP <= target - 1 - public_points
        // when the game is still ongoing (fixes endgame odds when opponent is at 13-14 public VP).
        int haul = 0;
        for (int r = 0; r < 5; ++r) haul = std::max<int>(haul, rival.hand[r]);
        const auto dev = development_cards(who);
        if (k == 0) {
            for (int c = 0; c < 5; ++c) row[10 + c] = static_cast<float>(dev[static_cast<std::size_t>(c)]) / kCardCount[c];
            const float mono = (!p.played_dev && p.dev[catan::MONOPOLY_CARD] > p.bought[catan::MONOPOLY_CARD]) ? 1.0f : 0.0f;
            row[15] = mono * static_cast<float>(std::min(haul, 12)) / 6.0f;
        } else {
            int held = 0, fresh = 0;
            for (int c = 0; c < 5; ++c) {
                held += p.dev[c];
                fresh += p.bought[c];
            }
            const int playable = p.played_dev ? 0 : std::min(held - fresh, unseen_total);
            if (held > 0 && unseen_total > 0) {
                const int V = unseen_cpp[4], A = unseen_total - V;
                const int cap = s.winner >= 0
                    ? 5
                    : std::max(0, rules_.victory_points_to_win - 1 - catan::public_points(s, who));
                const int v_min = std::max(0, held - A);
                const int v_max = std::max(v_min, std::min({held, V, cap}));
                double sum_w = 0.0, sum_vp = 0.0, p_no_mono = 0.0;
                const int M = unseen_cpp[2];
                for (int v = v_min; v <= v_max; ++v) {
                    const int a = held - v;
                    const double w = binom(V, v) * binom(A, a);
                    if (w <= 0.0) continue;
                    sum_w += w;
                    sum_vp += w * static_cast<double>(v);
                    if (playable > 0 && A > 0 && M > 0) {
                        double no_m = 0.0;
                        const double denom_a = binom(A, a), denom_h = binom(held, playable);
                        for (int m = 0; m <= std::min(M, a); ++m) {
                            no_m += (binom(M, m) * binom(A - M, a - m) / denom_a) *
                                    (binom(held - m, playable) / denom_h);
                        }
                        p_no_mono += w * no_m;
                    } else {
                        p_no_mono += w;
                    }
                }
                const double exp_vp = sum_w > 0.0 ? sum_vp / sum_w : 0.0;
                const double exp_act = std::max(0.0, static_cast<double>(held) - exp_vp);
                for (int c = 0; c < 4; ++c) {
                    const double cnt = A > 0 ? exp_act * static_cast<double>(unseen_cpp[c]) / static_cast<double>(A) : 0.0;
                    row[10 + c] = static_cast<float>(cnt) / kCardCount[c];
                }
                row[14] = static_cast<float>(exp_vp) / kCardCount[4];
                const float p_mono = sum_w > 0.0 ? static_cast<float>(std::clamp(1.0 - p_no_mono / sum_w, 0.0, 1.0)) : 0.0f;
                row[15] = p_mono * static_cast<float>(std::min(haul, 12)) / 6.0f;
            }
        }
    }
}

void FastGame::encode_oracle(int seat, float* o) const {
    const int them = 1 - seat;
    std::fill(o, o + GraphObsSpec::kOracleFeatures, 0.0f);
    const auto dev = development_cards(them);
    for (int c = 0; c < 5; ++c) o[c] = dev[static_cast<std::size_t>(c)] / 5.0f;
    for (int c = 0; c < 4; ++c) {
        o[5 + c] = (owned_at_start_[static_cast<std::size_t>(them)][static_cast<std::size_t>(c)] && dev[static_cast<std::size_t>(c)] > 0) ? 1.0f : 0.0f;
    }
    const int actual = catan::total_points(state_, them);
    o[9] = static_cast<float>(actual) / static_cast<float>(rules_.victory_points_to_win);
    o[10] = static_cast<float>(actual - catan::public_points(state_, them)) / 5.0f;
    const auto deck = development_deck();
    for (int c = 0; c < 5; ++c) o[11 + c] = deck[static_cast<std::size_t>(c)] / 14.0f;
}

gpu::GpuTopologyWire FastGame::pack_gpu_topology() {
    const FastLayout& L = FastLayout::get();
    const catan::Topology& t = catan::topology();
    gpu::GpuTopologyWire out{};
    for (int n = 0; n < kNodes; ++n) {
        out.neighbors[n] = t.neighbors[n];
        out.node_edge_mask_lo[n] = static_cast<std::uint64_t>(t.node_edge_mask[n]);
        out.node_edge_mask_hi[n] = static_cast<std::uint64_t>(t.node_edge_mask[n] >> 64);
        out.node_edge_count[n] = t.node_edge_count[n];
        out.node_tile_count[n] = t.node_tile_count[n];
        for (int k = 0; k < 3; ++k) {
            out.node_edges[n][k] = t.node_edges[n][k];
            out.node_tiles[n][k] = t.node_tiles[n][k];
        }
        out.node_to_fast[n] = static_cast<std::uint8_t>(L.node_to_fast[static_cast<std::size_t>(n)]);
        out.node_from_fast[n] = static_cast<std::uint8_t>(L.node_from_fast[static_cast<std::size_t>(n)]);
    }
    for (int i = 0; i < kTiles; ++i) {
        out.tile_mask[i] = t.tile_mask[i];
        for (int k = 0; k < 6; ++k) out.tile_nodes[i][k] = t.tile_nodes[i][k];
        out.tile_to_fast[i] = static_cast<std::uint8_t>(L.tile_to_fast[static_cast<std::size_t>(i)]);
        out.tile_from_fast[i] = static_cast<std::uint8_t>(L.tile_from_fast[static_cast<std::size_t>(i)]);
        out.robber_to_flat[i][0] = static_cast<std::int16_t>(L.robber_to_flat[static_cast<std::size_t>(i)][0]);
        out.robber_to_flat[i][1] = static_cast<std::int16_t>(L.robber_to_flat[static_cast<std::size_t>(i)][1]);
    }
    for (int e = 0; e < kEdges; ++e) {
        out.edge_nodes[e][0] = t.edge_nodes[e][0];
        out.edge_nodes[e][1] = t.edge_nodes[e][1];
        out.edge_to_fast[e] = static_cast<std::uint8_t>(L.edge_to_fast[static_cast<std::size_t>(e)]);
        out.edge_from_fast[e] = static_cast<std::uint8_t>(L.edge_from_fast[static_cast<std::size_t>(e)]);
    }
    for (int alt = 0; alt < 2; ++alt)
        for (int p = 0; p < 9; ++p)
            for (int k = 0; k < 2; ++k) out.port_nodes[alt][p][k] = t.port_nodes[alt][p][k];
    for (int a = 0; a < catan::ACTIONS; ++a) {
        out.plain_to_flat[a] = static_cast<std::int16_t>(L.plain_to_flat[static_cast<std::size_t>(a)]);
    }
    for (int g = 0; g < 5; ++g)
        for (int r = 0; r < 5; ++r)
            for (int rate = 0; rate < 5; ++rate)
                out.trade_to_flat[g][r][rate] =
                    static_cast<std::int16_t>(L.trade_to_flat[static_cast<std::size_t>(g)][static_cast<std::size_t>(r)][static_cast<std::size_t>(rate)]);
    out.flat_size = static_cast<std::int32_t>(L.flat_size);
    out.dice_reshuffle_below = static_cast<std::int32_t>(catan::DICE_RESHUFFLE_BELOW);
    out.dice_streak_clears = catan::DICE_STREAK_CLEARS ? 1 : 0;
    return out;
}

gpu::GpuRootWire FastGame::pack_gpu() const {
    gpu::GpuRootWire out{};
    // Board
    for (int i = 0; i < kTiles; ++i) {
        out.board.resources[i] = board_.resources[i];
        out.board.numbers[i] = board_.numbers[i];
        out.board.tile_resource_obs[i] = static_cast<std::int8_t>(tile_resource_[static_cast<std::size_t>(i)]);
        out.board.tile_number_obs[i] = static_cast<std::uint8_t>(tile_number_[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < 9; ++i) out.board.port_resources[i] = board_.port_resources[i];
    out.board.alternate_ports = board_.alternate_ports ? 1 : 0;
    for (int n = 0; n < kNodes; ++n) {
        out.board.node_port[n] = board_.node_port[n];
        out.board.node_pips[n] = board_.node_pips[n];
        out.board.node_port_obs[n] = static_cast<std::int8_t>(node_port_[static_cast<std::size_t>(n)]);
    }
    for (int num = 0; num < 13; ++num) {
        out.board.number_tile_count[num] = board_.number_tile_count[num];
        out.board.number_tiles[num][0] = board_.number_tiles[num][0];
        out.board.number_tiles[num][1] = board_.number_tiles[num][1];
    }
    // Config
    out.config.max_steps = config_.max_steps;
    out.config.turn_cap = rules_.turn_cap;
    out.config.victory_points = config_.victory_points;
    out.config.discard_threshold = config_.discard_threshold;
    out.config.friendly_robber_points = config_.friendly_robber_points;
    out.config.balanced_dice = config_.balanced_dice ? 1 : 0;
    // State
    const catan::State& s = state_;
    for (int seat = 0; seat < 2; ++seat) {
        const catan::Player& src = s.p[seat];
        gpu::GpuPlayerWire& dst = out.state.p[seat];
        dst.settlements = src.settlements;
        dst.cities = src.cities;
        dst.roads_lo = static_cast<std::uint64_t>(src.roads);
        dst.roads_hi = static_cast<std::uint64_t>(src.roads >> 64);
        for (int r = 0; r < 5; ++r) {
            dst.hand[r] = src.hand[r];
            dst.dev[r] = src.dev[r];
            dst.bought[r] = src.bought[r];
            dst.played[r] = src.played[r];
            dst.ratio[r] = src.ratio[r];
        }
        dst.played_dev = src.played_dev ? 1 : 0;
        std::uint8_t own_mask = 0;
        for (int c = 0; c < 4; ++c) {
            if (owned_at_start_[static_cast<std::size_t>(seat)][static_cast<std::size_t>(c)]) {
                own_mask |= static_cast<std::uint8_t>(1u << c);
            }
        }
        dst.owned_at_start_mask = own_mask;
    }
    out.state.turn = s.turn;
    out.state.steps = s.steps;
    out.state.num_turns = num_turns_;
    out.state.completed_turns = completed_turns_;
    out.state.last_bought[0] = static_cast<std::int16_t>(last_bought_[0]);
    out.state.last_bought[1] = static_cast<std::int16_t>(last_bought_[1]);
    out.state.total_sevens[0] = s.dice.total_sevens[0];
    out.state.total_sevens[1] = s.dice.total_sevens[1];
    out.state.streak_count = s.dice.streak_count;
    out.state.card_turns[0] = s.card_turns[0];
    out.state.card_turns[1] = s.card_turns[1];
    for (int r = 0; r < 5; ++r) {
        out.state.bank[r] = s.bank[r];
        out.state.deck[r] = s.deck[r];
    }
    for (int i = 0; i < 11; ++i) out.state.dice_deck[i] = s.dice.deck[i];
    for (int i = 0; i < 5; ++i) out.state.dice_recent[i] = s.dice.recent[i];
    out.state.dice_recent_len = s.dice.recent_len;
    out.state.streak_player = s.dice.streak_player;
    out.state.cur = s.cur;
    out.state.turn_player = s.turn_player;
    out.state.phase = static_cast<std::uint8_t>(s.phase);
    out.state.setup_count = s.setup_count;
    out.state.robber = s.robber;
    out.state.free_roads = s.free_roads;
    out.state.last_roll = s.last_roll;
    out.state.road_len[0] = s.road_len[0];
    out.state.road_len[1] = s.road_len[1];
    out.state.last_setup_node = s.last_setup_node;
    out.state.longest_road = s.longest_road;
    out.state.largest_army = s.largest_army;
    out.state.winner = s.winner;
    out.state.pre_roll = s.pre_roll ? 1 : 0;
    out.state.discard_count = s.discard_count;
    for (int i = 0; i < 2; ++i) {
        out.state.discard_player[i] = s.discards[i].player;
        out.state.discard_remaining[i] = s.discards[i].remaining;
        out.state.card_tested[i] = s.card_tested[i];
        out.state.card_held[i] = s.card_held[i];
        out.state.card_since[i] = s.card_since[i];
    }
    return out;
}

// ---------------------------------------------------------------- self-play

namespace {
float margin_of(const FastGame& g, int seat) {
    return static_cast<float>(g.actual_points(seat) - g.actual_points(1 - seat)) / static_cast<float>(g.target());
}
}  // namespace

FastSelfPlay::FastSelfPlay(int num_envs, std::uint64_t seed, FastRules rules, int threads, int observation)
    : rules_(rules),
      envs_(static_cast<std::size_t>(num_envs)),
      random_(seed),
      next_id_(static_cast<std::int64_t>(seed % 1000003ULL) * 1'000'000'000LL),
      threads_(std::max(1, threads)) {
    if (num_envs <= 0) throw std::invalid_argument("need at least one game");
    if (observation < 1 || observation > 4) throw std::invalid_argument("observation format is 1, 2, 3 or 4");
    observation_ = observation;
    final_players_.assign(static_cast<std::size_t>(num_envs) * 2 * GraphObsSpec::kPlayerFeatures, 0.0f);
    final_road_.assign(static_cast<std::size_t>(num_envs), -1);
    final_army_.assign(static_cast<std::size_t>(num_envs), -1);
    final_nodes_.assign(static_cast<std::size_t>(num_envs) * kNodes, 0);
    final_edges_.assign(static_cast<std::size_t>(num_envs) * kEdges, 0);
    for (Env& env : envs_) {
        env.id = next_id_++;
        env.game = std::make_unique<FastGame>(static_cast<std::uint64_t>(env.id), rules_);
        env.game->advance();
    }
}

void FastSelfPlay::capture_turn_ends(bool on) {
    capture_ = on;
    if (!on || !end_count_.empty()) return;
    const auto rows = static_cast<std::size_t>(turn_end_capacity());
    const ObsShape shape = obs_shape(observation_);
    end_tiles_.assign(rows * static_cast<std::size_t>(kTiles * shape.tile), 0.0f);
    end_nodes_.assign(rows * static_cast<std::size_t>(kNodes * shape.node), 0.0f);
    end_edges_.assign(rows * static_cast<std::size_t>(kEdges * shape.edge), 0.0f);
    end_players_.assign(rows * static_cast<std::size_t>(2 * shape.player), 0.0f);
    end_global_.assign(rows * static_cast<std::size_t>(shape.global), 0.0f);
    end_oracle_.assign(rows * GraphObsSpec::kOracleFeatures, 0.0f);
    end_count_.assign(static_cast<std::size_t>(num_envs()), 0);
    end_seat_.assign(rows, 0);
    end_id_.assign(rows, 0);
    end_event_.assign(rows, 0);
}

void FastSelfPlay::capture_chance(bool on) {
    chance_on_ = on;
    if (on) chance_.resize(envs_.size());
}

std::int64_t FastSelfPlay::chance_count() const {
    std::int64_t total = 0;
    for (const auto& rows : chance_) total += static_cast<std::int64_t>(rows.size());
    return total;
}

std::int64_t FastSelfPlay::take_chance(float* tiles, float* nodes, float* edges, float* players, float* global,
                                       float* oracle, std::int64_t* env, std::int64_t* event, float* prob,
                                       std::uint8_t* actual, std::int64_t* seat, float* known) const {
    std::vector<std::size_t> first(chance_.size() + 1, 0);
    for (std::size_t i = 0; i < chance_.size(); ++i) first[i + 1] = first[i] + chance_[i].size();
    const ObsShape shape = obs_shape(observation_);
    const auto same = [](const float* base, std::size_t a, std::size_t b, int width) {
        const auto w = static_cast<std::size_t>(width);
        return std::memcmp(base + a * w, base + b * w, w * sizeof(float)) == 0;
    };
    parallel_for(static_cast<int>(chance_.size()), threads_, [&](int i) {
        const auto& rows = chance_[static_cast<std::size_t>(i)];
        for (std::size_t j = 0; j < rows.size(); ++j) {
            const std::size_t r = first[static_cast<std::size_t>(i)] + j;
            const ChanceRow& row = rows[j];
            env[r] = i;
            event[r] = row.event;
            prob[r] = row.prob;
            actual[r] = row.actual ? 1 : 0;
            const FastGame& c = row.game;
            if (c.over()) {
                seat[r] = 0;
                known[r] = c.winner() == 0 ? 1.0f : (c.winner() == 1 ? -1.0f : 0.0f);
                continue;
            }
            const int s = row.seat;
            seat[r] = s;
            known[r] = std::numeric_limits<float>::quiet_NaN();
            c.encode(s, tiles + r * static_cast<std::size_t>(kTiles * shape.tile),
                     nodes + r * static_cast<std::size_t>(kNodes * shape.node),
                     edges + r * static_cast<std::size_t>(kEdges * shape.edge),
                     players + r * static_cast<std::size_t>(2 * shape.player),
                     global + r * static_cast<std::size_t>(shape.global), nullptr, observation_);
            c.encode_oracle(s, oracle + r * GraphObsSpec::kOracleFeatures);
            // An earlier outcome of the same event that reads exactly the same (e.g. two dice totals on which
            // nobody collects): known = 2 + how many rows back it is, so the caller can ask about it once.
            for (std::size_t back = 1; back <= j && rows[j - back].event == row.event; ++back) {
                const std::size_t q = r - back;
                if (rows[j - back].game.over() || known[q] == known[q]) continue;   // decided, or itself a repeat
                if (same(tiles, r, q, kTiles * shape.tile) && same(nodes, r, q, kNodes * shape.node) &&
                    same(edges, r, q, kEdges * shape.edge) && same(players, r, q, 2 * shape.player) &&
                    same(global, r, q, shape.global) && same(oracle, r, q, GraphObsSpec::kOracleFeatures)) {
                    known[r] = 2.0f + static_cast<float>(back);
                    break;
                }
            }
        }
    });
    return static_cast<std::int64_t>(first.back());
}

int FastSelfPlay::take_turn_ends(float* tiles, float* nodes, float* edges, float* players, float* global,
                                 float* oracle, std::int64_t* seat, std::int64_t* game_id, std::int64_t* events) {
    int count = 0;
    const ObsShape shape = obs_shape(observation_);
    const auto row = [](float* to, const std::vector<float>& from, int size, std::size_t dst, std::size_t src) {
        const auto width = static_cast<std::size_t>(size);
        std::copy_n(from.data() + src * width, width, to + dst * width);
    };
    for (std::size_t i = 0; i < end_count_.size(); ++i) {
        for (int j = 0; j < end_count_[i]; ++j) {
            const std::size_t r = i * kTurnEnds + static_cast<std::size_t>(j);
            const auto d = static_cast<std::size_t>(count);
            row(tiles, end_tiles_, kTiles * shape.tile, d, r);
            row(nodes, end_nodes_, kNodes * shape.node, d, r);
            row(edges, end_edges_, kEdges * shape.edge, d, r);
            row(players, end_players_, 2 * shape.player, d, r);
            row(global, end_global_, shape.global, d, r);
            row(oracle, end_oracle_, GraphObsSpec::kOracleFeatures, d, r);
            seat[count] = end_seat_[r];
            game_id[count] = end_id_[r];
            if (events) events[count] = end_event_[r];
            ++count;
        }
        end_count_[i] = 0;
    }
    return count;
}

void FastSelfPlay::final_awards(std::int64_t* road, std::int64_t* army) const {
    std::copy(final_road_.begin(), final_road_.end(), road);
    std::copy(final_army_.begin(), final_army_.end(), army);
}

void FastSelfPlay::final_players(float* players) const {
    std::copy(final_players_.begin(), final_players_.end(), players);
}

void FastSelfPlay::final_board(std::int8_t* nodes, std::int8_t* edges) const {
    std::copy(final_nodes_.begin(), final_nodes_.end(), nodes);
    std::copy(final_edges_.begin(), final_edges_.end(), edges);
}

int FastSelfPlay::draw_pool_id() {
    if (pool_weights_.size() == static_cast<std::size_t>(pool_size_)) {
        std::discrete_distribution<int> pick(pool_weights_.begin(), pool_weights_.end());
        return pick(random_);
    }
    return static_cast<int>(random_() % static_cast<std::uint64_t>(pool_size_));
}

void FastSelfPlay::set_pool(int size, double fraction, std::vector<double> weights) {
    pool_size_ = std::max(0, size);
    pool_fraction_ = fraction;
    if (!weights.empty() && weights.size() != static_cast<std::size_t>(pool_size_)) {
        throw std::invalid_argument("one pool weight per pool network");
    }
    pool_weights_ = std::move(weights);
}

void FastSelfPlay::observe(float* tiles, float* nodes, float* edges, float* players, float* global,
                           std::uint8_t* mask, std::int64_t* seat, std::int64_t* policy,
                           std::int64_t* game_id, std::int64_t* hidden_vp, float* margin,
                           const std::int64_t* seats, float* oracle) const {
    const ObsShape shape = obs_shape(observation_);
    const std::size_t ts = static_cast<std::size_t>(kTiles * shape.tile);
    const std::size_t ns = static_cast<std::size_t>(kNodes * shape.node);
    const std::size_t es = static_cast<std::size_t>(kEdges * shape.edge);
    const std::size_t ps = static_cast<std::size_t>(2 * shape.player);
    const std::size_t gs = static_cast<std::size_t>(shape.global);
    const std::size_t ms = action_size();
    parallel_for(num_envs(), threads_, [&](int i) {
        const Env& env = envs_[static_cast<std::size_t>(i)];
        const FastGame& game = *env.game;
        const int acting = game.current_player();
        const int s = seats != nullptr ? static_cast<int>(seats[i]) : acting;
        const auto k = static_cast<std::size_t>(i);
        game.encode(s, tiles + k * ts, nodes + k * ns, edges + k * es, players + k * ps, global + k * gs,
                    mask + k * ms, observation_);
        seat[i] = s;
        policy[i] = (env.opponent_seat == acting) ? env.pool_id + 1 : 0;
        game_id[i] = env.id;
        hidden_vp[i] = std::min(5, game.actual_points(1 - s) - game.public_points(1 - s));
        margin[i] = margin_of(game, s);
        if (oracle != nullptr) {
            game.encode_oracle(s, oracle + k * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
        }
    });
}

int FastSelfPlay::step(const std::int64_t* actions, std::uint8_t* finished, std::int64_t* winner,
                       float* final_margin, std::int64_t* turns, std::int64_t* ended_id) {
    const int n = num_envs();
    parallel_for(n, threads_, [&](int i) {
        Env& env = envs_[static_cast<std::size_t>(i)];
        FastGame& game = *env.game;
        const auto k = static_cast<std::size_t>(i);
        if (capture_) end_count_[k] = 0;
        if (chance_on_) chance_[k].clear();
        int events = 0;   // chance events of this game in this step so far
        if (actions[i] == -1) {   // held: this game waits at its decision (see the header)
            finished[i] = 0;
            return;
        }
        if (actions[i] <= -2) {   // resigned: -2 => seat 0 wins, -3 => seat 1 wins (aux end targets masked in Python)
            finished[i] = 1;
            winner[i] = (actions[i] == -2) ? 0 : 1;
            final_road_[k] = -1;
            final_army_[k] = -1;
            final_margin[2 * i] = 0.0f;
            final_margin[2 * i + 1] = 0.0f;
            turns[i] = game.num_turns();
            ended_id[i] = env.id;
            return;
        }
        // The chosen move, then chance and forced moves up to the next real decision (as step_flat),
        // recording the position each time a learner seat's move passes the turn.
        const auto record = [&](int seat) {   // the position as `seat` sees it, set aside for the trainer
            if (env.opponent_seat == seat || end_count_[k] >= kTurnEnds) return;
            const std::size_t r = k * kTurnEnds + end_count_[k]++;
            const ObsShape shape = obs_shape(observation_);
            game.encode(seat, end_tiles_.data() + r * static_cast<std::size_t>(kTiles * shape.tile),
                        end_nodes_.data() + r * static_cast<std::size_t>(kNodes * shape.node),
                        end_edges_.data() + r * static_cast<std::size_t>(kEdges * shape.edge),
                        end_players_.data() + r * static_cast<std::size_t>(2 * shape.player),
                        end_global_.data() + r * static_cast<std::size_t>(shape.global), nullptr, observation_);
            game.encode_oracle(seat, end_oracle_.data() + r * GraphObsSpec::kOracleFeatures);
            end_seat_[r] = seat;
            end_id_[r] = env.id;
            end_event_[r] = events;
        };
        const auto play = [&](int id) {
            const int mover = game.current_player();
            const int turn_before = game.turn_player();
            const bool was_setup = game.state().phase == catan::PLACE_SETTLEMENT || game.state().phase == catan::PLACE_ROAD;
            game.act(id);
            if (!capture_ || game.over()) return;
            const bool setup = game.state().phase == catan::PLACE_SETTLEMENT || game.state().phase == catan::PLACE_ROAD;
            if (was_setup && !setup) {
                // Setup has just ended: the board before the first roll, from both seats. This is the
                // position the opening search asks the win estimate about.
                record(0);
                record(1);
            } else if (game.turn_player() != turn_before) {
                record(mover);
                record(game.turn_player());
            }
        };
        play(game.fast_id(static_cast<int>(actions[i])));
        std::uint8_t forced[catan::ACTIONS];
        while (!game.over()) {
            if (game.chance_pending()) {
                std::uint32_t odds[11];
                const int outcomes = chance_on_ ? game.chance_weights(odds) : 0;
                double total = 0;
                for (int o = 0; o < outcomes; ++o) total += odds[o];
                if (total <= 0) {
                    game.resolve_random();
                    continue;
                }
                // every outcome this event could have had, each played on to where the win estimate is read
                auto& rows = chance_[k];
                int at[11];
                for (int o = 0; o < outcomes; ++o) {
                    at[o] = -1;
                    if (odds[o] == 0) continue;
                    at[o] = static_cast<int>(rows.size());
                    rows.push_back(ChanceRow{game, events, static_cast<float>(odds[o] / total), false, game.current_player()});
                    FastGame& c = rows.back().game;
                    c.resolve(o);
                    std::uint8_t ids[catan::ACTIONS];
                    while (!c.over() && !c.chance_pending() && c.state().phase != catan::PRE_ROLL && c.legal(ids) == 1) {
                        c.act(ids[0]);
                    }
                }
                const int drawn = game.resolve_random_outcome();
                if (drawn >= 0 && drawn < outcomes && at[drawn] >= 0) rows[static_cast<std::size_t>(at[drawn])].actual = true;
                ++events;
                continue;
            }
            if (game.legal(forced) != 1) break;
            play(forced[0]);
        }
        finished[i] = game.over() ? 1 : 0;
        if (finished[i]) {
            final_road_[k] = game.state().longest_road;
            final_army_[k] = game.state().largest_army;
            {   // the final board, read off seat 0's observation (its rows are the network's rows)
                std::vector<float> t(kTiles * GraphObsSpec::kTileFeatures), nd(kNodes * GraphObsSpec::kNodeFeatures),
                    ed(kEdges * GraphObsSpec::kEdgeFeatures), pl(2 * GraphObsSpec::kPlayerFeatures),
                    gl(GraphObsSpec::kGlobalFeatures);
                game.encode(0, t.data(), nd.data(), ed.data(), pl.data(), gl.data(), nullptr);
                std::copy(pl.begin(), pl.end(), final_players_.begin() + static_cast<std::ptrdiff_t>(k * pl.size()));
                for (int v = 0; v < kNodes; ++v) {
                    const float* row = nd.data() + v * GraphObsSpec::kNodeFeatures;
                    final_nodes_[k * kNodes + static_cast<std::size_t>(v)] =
                        static_cast<std::int8_t>(row[0] + row[1] > 0 ? 1 : (row[2] + row[3] > 0 ? 2 : 0));
                }
                for (int e = 0; e < kEdges; ++e) {
                    const float* row = ed.data() + e * GraphObsSpec::kEdgeFeatures;
                    final_edges_[k * kEdges + static_cast<std::size_t>(e)] =
                        static_cast<std::int8_t>(row[0] > 0 ? 1 : (row[1] > 0 ? 2 : 0));
                }
            }
            winner[i] = game.winner();
            final_margin[2 * i] = margin_of(game, 0);
            final_margin[2 * i + 1] = margin_of(game, 1);
            turns[i] = game.num_turns();
            ended_id[i] = env.id;
        }
    });
    std::vector<int> ended;
    for (int i = 0; i < n; ++i) {
        if (finished[i]) ended.push_back(i);
    }
    std::vector<std::pair<int, int>> pool(ended.size(), {-1, -1});
    std::vector<std::int64_t> ids(ended.size());
    for (std::size_t k = 0; k < ended.size(); ++k) {
        ids[k] = next_id_++;
        if (pool_size_ > 0 && std::uniform_real_distribution<double>(0, 1)(random_) < pool_fraction_) {
            pool[k] = {static_cast<int>(random_() % 2), draw_pool_id()};
        }
    }
    parallel_for(static_cast<int>(ended.size()), threads_, [&](int k) {
        Env& env = envs_[static_cast<std::size_t>(ended[static_cast<std::size_t>(k)])];
        env.id = ids[static_cast<std::size_t>(k)];
        env.game = std::make_unique<FastGame>(static_cast<std::uint64_t>(env.id), rules_);
        env.opponent_seat = pool[static_cast<std::size_t>(k)].first;
        env.pool_id = pool[static_cast<std::size_t>(k)].second;
        env.game->advance();
    });
    return static_cast<int>(ended.size());
}

}  // namespace cppanatron
