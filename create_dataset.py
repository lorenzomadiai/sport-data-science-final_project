import json
import pandas as pd
import sys

# === CONFIGURATION ===

with open("matches/matches_Spain.json", "r", encoding="utf-8") as f:
    matches = json.load(f)
    
match_dict = {match["wyId"]: match for match in matches}

# Tags that indicate ball loss scenarios
BALL_LOSS_TAGS = [1802, 2001, 1302, 701]  # Not accurate, Dangerous ball lost, Missed ball, Lost

# Event ID for a shot
SHOT_EVENT_ID = 10
AUTOGOL_EVENT_ID = 7
SHOT_SUBEVENT_ID = 100
AUTOGOL_SUBEVENT_ID = 72

# Time window (in seconds) after a ball loss to check for a threat
WINDOW = 15 
# Dictionary of event types and corresponding subtypes that are considered valid ball losses
BALL_EVENTS = {
    1: [10, 11, 12, 13],       # Duels: all types
    7: [72],                   # Touch: failed touches
    8: [80, 81, 82, 83, 84, 85, 86],  # Passes: all types
}

# === FUNCTION DEFINITIONS ===
def compute_shot_danger(event):
    tag_ids = [tag["id"] for tag in event.get("tags", [])]

    # Define post tags
    post_tags = set(range(1217, 1224))  # pbr to ptr

    if 101 in tag_ids:
        return 1.00  # Goal
    elif 102 in tag_ids:
        # print("Own goal detected")
        return 0.90  # Own goal 
    elif 1801 in tag_ids and 101 not in tag_ids:
        return 0.80  # Accurate but not a goal (e.g. saved shot)
    elif 2101 in tag_ids:
        return 0.50  # Blocked shot
    elif any(tag_id in post_tags for tag_id in tag_ids):
        return 0.70  # Hit post or crossbar
    elif 1802 in tag_ids or 1302 in tag_ids:
        return 0.3  # Off target or missed
    else:
        return 0.2  # Default for unknown/neutral outcomes



# Check if the event has any of the tags that indicate a ball loss
def has_loss_tag(event):
    return any(tag.get("id") in BALL_LOSS_TAGS for tag in event.get("tags", []))

# Determine whether a given event is a ball loss event
def is_ball_loss(event, attacking_team_id):
    # Check if the event was a pass from the attacking team
    if event["eventId"] == 8 and event["teamId"] == attacking_team_id:
        # Check if the subEventId is in the list of valid subEventIds for that eventId
        if event["subEventId"] in BALL_EVENTS[event["eventId"]]:
            # Check if the event has a loss tag
            return (has_loss_tag(event), None)
    # Check if the event was a duel from the attacking team
    elif event["eventId"] == 1 and event["teamId"] == attacking_team_id:
        
        # Check if the subEventId is in the list of valid subEventIds for that eventId
        if event["subEventId"] in BALL_EVENTS[event["eventId"]]:
            # Check if the duel is lost by the attacking team
            return (duel_lost(event), None)
    # Check if the event was a duel from the opponent team
    elif event["eventId"] == 1 and event["teamId"] != attacking_team_id:

        defending_team_id = event["teamId"]
        # Check if the subEventId is in the list of valid subEventIds for that eventId
        if event["subEventId"] in BALL_EVENTS[event["eventId"]]:
            # Check if the opponent team won the duel and the attacking team lost possession
            return (duel_won(event), defending_team_id)
    return (False, None)
    

# Check if a given event is a shot from the opponent, within the specified time window and same period
def is_shot(event):
    goal = event["eventId"] == SHOT_EVENT_ID and event["subEventId"] == SHOT_SUBEVENT_ID 
    autogoal = event["eventId"] == AUTOGOL_EVENT_ID and event["subEventId"] == AUTOGOL_SUBEVENT_ID
    
    return goal or autogoal
        
def has_accurate_pass(event):
    return (
        any(tag.get("id") == 1801 for tag in event.get("tags", []))  # Accurate pass tag
    )
    
def duel_not_lost(event):
    duel_lost = any(tag.get("id") == 701 for tag in event.get("tags", []))  # Return True if the duel is NOT lost (i.e., tag 701 is absent)
    return (not duel_lost)

    
def duel_not_won(event):
    duel_won = any(tag.get("id") == 703 for tag in event.get("tags", []))  # Return True if the duel is NOT won (i.e., tag 703 is absent)
    return (not duel_won)
    
    
def duel_lost(event):
    return (
        any(tag.get("id") == 701 for tag in event.get("tags", []))  # Duel lost tag
    )
    
def duel_won(event):
    return (
        any(tag.get("id") == 703 for tag in event.get("tags", []))  # Duel won tag
    )
    
# Get the opponent team ID from the match data, given the match ID and known team ID
def get_opponent_team_id(match_id, known_team_id):
    match = match_dict.get(match_id)
    if not match:
        return None
    team_ids = list(match["teamsData"].keys())
    for tid in team_ids:
        if int(tid) != known_team_id:
            return int(tid)
    return None 

# Check if the attaching team has still possession of the ball in the future events
def is_maintaining_ball_possession(future_event, team_id):

    if future_event["eventId"] == 8 and future_event["teamId"] == team_id:
        # Check if the pass is accurate -> the team still has possession
        return has_accurate_pass(future_event)
    
    elif future_event["eventId"] == 1 and future_event["teamId"] == team_id:
        # Check if the duel is not lost -> the team still has possession
        return duel_not_lost(future_event) 
    
    elif future_event["eventId"] == 1 and future_event["teamId"] != team_id:
        # Check if the duel is not won by the opponent team -> the team still has possession
        return duel_not_won(future_event)
    
    elif future_event["eventId"] == 8 and future_event["teamId"] != team_id:
        # If the event is a pass from the opponent team -> the team lost possession
        return False
    
    # IMPORTANT: If the event is not a pass or duel, we assume the team still HAS possession
    return True

# Get the total number of goals scored in a match by summing the scores of both teams
def get_total_goals(match_id):
    for match in matches:
        if match["wyId"] == match_id:
            teams = match["teamsData"]
            goals = sum(team["score"] for team in teams.values())
            return goals
    return None  




def analyze_possession_change(event_index, events):

    event_ball_loss = events[event_index]
    event_new_attack = events[event_index + 1] if event_index + 1 < len(events) else None
    
    match_id = event_ball_loss["matchId"]
    new_match_or_action_started = False
    
    change_of_possession = False
    
    event_time = event_ball_loss["eventSec"]
    match_period = event_ball_loss["matchPeriod"]
    

    # Extract (x, y) position
    pos = event_ball_loss.get("positions", [{}])
    x, y = pos[0].get("x", None), pos[0].get("y", None)


    # Normalize special cases
    is_corner_pos = (x == 100 and y == 100) or (x == 0 and y == 0)
    is_goal_kick_or_save= (event_ball_loss["eventId"] == 9 or event_ball_loss["subEventName"] == "Goal kick")

    if is_corner_pos and is_goal_kick_or_save:
        x = 0
        y = 50  # Center of the goal area
    '''
    
    # Extract (x, y) position
    pos = event.get("positions", [{}])
    x1, y1 = pos[0].get("x", None), pos[0].get("y", None)

        # Normalize special cases
    if (x1 == 100 and y1 == 100) or (x1 == 0 and y1 == 0):
        # If the position is (100, 100), it means the position is not available
        x, y = 100, 50
    else:
        x = x1
        y = y1
    '''

    # Time window for threat detection
    time_window = (event_time, event_time + WINDOW)
    future_events = events[event_index + 2 : event_index + 50]
    threat = 0
    future_events_checked = set()
    idx = 0  # Index for future events
    last_event_checked = None
    goals_scored = 0
    attacking_team_id = event_new_attack["teamId"]
    defending_team_id = get_opponent_team_id(match_id, attacking_team_id)
    
    future_events_checked.add(event_new_attack["id"])
    
    for e_future in future_events:
        future_id = e_future["id"]
        idx += 1
        
        # Check if the future event is in another match or period
        if (match_period == "1H" and e_future["matchPeriod"] == "2H") or \
           (match_period == "2H" and e_future["matchPeriod"] == "ET") or \
           (e_future["matchId"] != match_id):

            new_match_or_action_started = True
            break
        
        # Check if the future event is outside the time window
        if e_future["eventSec"] > time_window[1]:

            new_match_or_action_started = True
            break

        # Check if the future event is a shot from the offensive team
        if is_shot(e_future):
            threat = compute_shot_danger(e_future)
            if float(threat) >= 0.9:
                # If the shot is a goal, increment the goals scored
                goals_scored += 1
                
            last_event_checked = e_future

            new_match_or_action_started = True
            future_events_checked.add(future_id)
            break

        # Check if the ball possession is maintained by the attacking team
        has_possession = is_maintaining_ball_possession(e_future, attacking_team_id)
        # If the attacking team still has possession, continue checking future events
        if has_possession:
            last_event_checked = e_future
            future_events_checked.add(future_id)
        else:
            if e_future["teamId"] != attacking_team_id:
                # If the future event is from the opponent team, it indicates a change of possession
                change_of_possession = True
            else:
                new_match_or_action_started = True
            break
    
    duration = last_event_checked["eventSec"] - event_time if last_event_checked else 0
    goals_scored_actual = get_total_goals(match_id)
    
    # Return the analyzed data as a dictionary, giving the ball loss situation and potential threats
    data = {
        "x": x,
        "y": y,
        "matchId": match_id,
        "attacking_teamId": attacking_team_id,
        "defensive_teamId": defending_team_id,
        "eventSec": event_time,
        "matchPeriod": match_period,
        "eventId": event_ball_loss["eventId"],
        "subEventId": event_ball_loss["subEventId"],
        "is_threat": float(threat),
        "action_duration": duration,
        "goal_conceded_losing_possession": goals_scored,
        "goals_conceded_total": goals_scored_actual,
    }
    
    # Update the attacking team ID for the next iteration
    return (data, future_events_checked, new_match_or_action_started, change_of_possession)
    

# Main function to process all events from a match and extract ball loss situations with following threats
def process_match(events):
    full_data = []
    new_match_or_action_started = True
    change_of_possession = False
    future_events_checked = set()
    matches_played = set()  # To track matches that have already been processed
    

    for i, event in enumerate(events):
        
        if event['id'] in future_events_checked:
            # Skip events that have already been checked
            continue
        
        
        if new_match_or_action_started:
            # Initialize the team IDs from the first event
            new_attacking_team_id = event["teamId"]
            matches_played.add(event["matchId"])
            
        
            ball_loss1, _ = is_ball_loss(event, new_attacking_team_id)
            
            # A change of possession is detected if the ball is lost by the attacking team and the next event is a pass from the opponent team
            event_new_attack = events[i + 1] if i + 1 < len(events) else None
            if event_new_attack is not None and ball_loss1 and event_new_attack["teamId"] != new_attacking_team_id:
                
                event_data, future_events_checked, new_match_or_action_started, change_of_possession = analyze_possession_change(
                    event_index=i, events=events)
                # Append the data to the result list
                full_data.append(event_data)
                
        elif change_of_possession:
            change_of_possession = False
            # There has been a change of possession, so we check the next event
            event_data, future_events_checked, new_match_or_action_started, change_of_possession = analyze_possession_change(
                event_index=i - 1, events=events)
                        
            # Append the data to the result list
            full_data.append(event_data)
            
            
            
            
    # Return the full result as a DataFrame
    return pd.DataFrame(full_data)

# === USAGE EXAMPLE ===


with open("events/events_Spain.json", "r", encoding="utf-8") as f:
    events = json.load(f)

# Process the events to extract ball losses and threats
df = process_match(events)

# Find the number of ball loss events
print(f"Number of ball loss events: {len(df)}")

# Print the number of unique matches
print(f"Number of unique matches: {df['matchId'].nunique()}")

df_filtered = df[(df["action_duration"] >= 2) & (df["is_threat"] >= 0)]

#print data points where the threat is greater than 0.5
#print("Data points with threat greater than 0.5:")
# print(df_filtered[df_filtered["is_threat"] > 0.1])
# print length of the filtered DataFrame
#print(f"Length of filtered DataFrame: {len(df_filtered)}")


# Calcola la media delle coordinate
mean_x = df_filtered["x"].mean()
mean_y = df_filtered["y"].mean()

#########################################################################

# Save the filtered DataFrame to a new CSV file
df_filtered.to_csv("data/Spain_ball_loss_threats_filtered.csv", index=False)

#########################################################################

print(f"Average X for threats >= 0: {mean_x}")
print(f"Average Y for threats >= 0: {mean_y}")

# Filtra solo i valori uguali a 0.9 o 1 per il calcolo dei goal concessi dopo perdita possesso
df_filtered_new = df_filtered[df_filtered["goal_conceded_losing_possession"].isin([0.9, 1])]


# Sum total goals predicted and actual for each matchid
total_goals = df_filtered_new.groupby("matchId").agg(
    total_goals_conceded_losing_poss=("goal_conceded_losing_possession", "sum"),
    total_goals_actual=("goals_conceded_total", "mean"),
).reset_index()

goals_conc_losing_ball= total_goals["total_goals_conceded_losing_poss"].sum()
goals_actual_conc = total_goals["total_goals_actual"].sum()

print(f"Total goals conceded in maximum 10 seconds from losing possession: {goals_conc_losing_ball}")
print(f"Total goals conceded: {goals_actual_conc}")