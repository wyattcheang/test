from gql import gql

UPSERT_RACE = gql(
    """
    mutation UpsertRace($raceid: String!, 
                        $type: String!, 
                        $nh: Int!,
                        $program: String!, 
                        $course: Int, 
                        $distance: Int,
                        $width: Int,
                        $height: Int) {
        upsertRace(data: {
            raceid: $raceid,
            type: $type,
            nh: $nh,
            program: $program,
            course: $course,
            distance: $distance,
            width: $width,
            height: $height
        })
    }
    """
)

UPSERT_RACE_RESULT = gql(
    """
    mutation UpsertRaceResult($data: RaceResultInput!) {
        upsertRaceResult(data: $data)
    }
    """
)

GET_RACES = gql(
    """
    query getRaces(
        $raceids: [String!]
        $tracks: [Int!]
        $type: String
        $startDate: Int
        $endDate: Int
        $isProduction: Boolean
        $serverIndex: Int
        $startUpdatedAt: DateTime
        $endUpdatedAt: DateTime
    ) {
        races(
            raceids: $raceids
            tracks: $tracks
            type: $type
            startDate: $startDate
            endDate: $endDate
            isProduction: $isProduction
            startUpdatedAt: $startUpdatedAt
            endUpdatedAt: $endUpdatedAt
            serverIndex: $serverIndex
        ) {
            raceid
            type
            nh
            program
            course
            distance
            width
            height
            track
        }
    }
    """
)

GET_DROP_SIMULATION_RACEIDS = gql(
    """
    query ExtraRaces($tracks: [Int!], $type: String, $startDate: Int, $endDate: Int) {
        extraRaces(key: "drop_simulation", tracks: $tracks, type: $type, startDate: $startDate, endDate: $endDate) {
            raceid
        }
    }
"""
)

UPSERT_DROP_SIMULATION_RACE = gql(
    """
    mutation UpsertDropSimulationRace($raceid: String!, $value: String) {
        upsertRaceExtra(
            data: { raceid: $raceid, key: "drop_simulation", value: $value }
        )
    }
    """
)


GET_RACEIDS = gql(
    """
    query getRaces(
        $raceids: [String!]
        $tracks: [Int!]
        $type: String
        $startDate: Int
        $endDate: Int
        $isProduction: Boolean
        $serverIndex: Int
        $startUpdatedAt: DateTime
        $endUpdatedAt: DateTime
    ) {
        races(
            raceids: $raceids
            tracks: $tracks
            type: $type
            startDate: $startDate
            endDate: $endDate
            isProduction: $isProduction
            startUpdatedAt: $startUpdatedAt
            endUpdatedAt: $endUpdatedAt
            serverIndex: $serverIndex
        ) {
            raceid
        }
    }
    """
)

GET_RACE_RESULT = gql(
    """
        query RaceResult(
        $serverIndex: Int!
        $isProduction: Boolean!
        $type: String
        $raceids: [String!]
        $tracks: [Int!]
        $startDate: Int
        $endDate: Int
        $startUpdatedAt: DateTime
        $endUpdatedAt: DateTime
    ) {
        raceResult(
            serverIndex: $serverIndex
            isProduction: $isProduction
            type: $type
            raceids: $raceids
            tracks: $tracks
            startDate: $startDate
            endDate: $endDate
            startUpdatedAt: $startUpdatedAt
            endUpdatedAt: $endUpdatedAt
        ) {
            race {
                raceid
                type
                nh
                program
                course
                distance
                width
                height
            }
            result {
                frame
                videoLength
                fps
                models
                serverIndex
                isProduction
                updatedAt
                createdAt
                extraInfo
                triggers {
                    type
                    property
                    frame
                    logAt
                }
            }
        }
    }
    """
)

GET_RACE_RESULT_EXTRA_INFO = gql(
    """
        query RaceResult(
        $serverIndex: Int!
        $isProduction: Boolean!
        $type: String
        $raceids: [String!]
        $tracks: [Int!]
        $startDate: Int
        $endDate: Int
        $startUpdatedAt: DateTime
        $endUpdatedAt: DateTime
    ) {
        raceResult(
            serverIndex: $serverIndex
            isProduction: $isProduction
            type: $type
            raceids: $raceids
            tracks: $tracks
            startDate: $startDate
            endDate: $endDate
            startUpdatedAt: $startUpdatedAt
            endUpdatedAt: $endUpdatedAt
        ) {
            race {
                raceid
            }
            result {
                extraInfo
            }
        }
    }
    """
)

MISS_RACE_RESULTS = gql(
    """
    query MissRaceResults(
        $tracks: [Int!]
        $type: String
        $startDate: Int
        $endDate: Int
        $isProduction: Boolean
        $serverIndex: Int
        $startUpdatedAt: DateTime
        $endUpdatedAt: DateTime
        $threshold: Float
    ) {
        missRaceResults(
            tracks: $tracks
            type: $type
            startDate: $startDate
            endDate: $endDate
            isProduction: $isProduction
            startUpdatedAt: $startUpdatedAt
            endUpdatedAt: $endUpdatedAt
            serverIndex: $serverIndex
            threshold: $threshold
        ) {
            raceid
            type
            nh
            program
            course
            distance
            width
            height
            track
            results {
                frame
                videoLength
                fps
                models
                serverIndex
                isProduction
                updatedAt
                createdAt
                extraInfo
                triggers {
                    type
                    property
                    frame
                    time
                    logAt
                }
            }
        }
    }
    """
)
