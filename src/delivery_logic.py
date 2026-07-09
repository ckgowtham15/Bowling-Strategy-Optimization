def get_bowler_type(context):
    if context['fast_delivery'] == 1:
        return "FAST"
    elif context['spin_delivery'] == 1:
        return "SPIN"
    return "UNKNOWN"


def recommend_delivery(bowler_type, phase, wicket_prob):
    # FAST BOWLERS
    if bowler_type == "FAST":
        if phase == "Death":
            if wicket_prob >= 0.6:
                return "Yorker", "Slower Ball"
            else:
                return "Slower Ball", "Wide Yorker"

        if phase == "Middle":
            if wicket_prob >= 0.5:
                return "Bouncer", "Hard Length"
            else:
                return "Back of Length", "Cutters"

        return "Full Length", "Good Length"

    # SPIN BOWLERS
    if bowler_type == "SPIN":
        if phase == "Middle":
            if wicket_prob >= 0.6:
                return "Googly", "Carrom Ball"
            else:
                return "Flat Off Spin", "Top Spin"

        if phase == "Death":
            return "Arm Ball", "Faster Slider"

        return "Flighted Delivery", "Looped Off Spin"

    return "Unknown", "Unknown"